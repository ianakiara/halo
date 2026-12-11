"""Single-GPU Muse Glimmer SFT trainer subclass and row-split helpers, kept outside ``halo/trainers/sft.py``."""

from __future__ import annotations

import logging
from contextlib import nullcontext

import torch
from peft import PeftModel
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerForConditionalGeneration

from halo.env import sft_row_split, sft_row_split_target_tokens_override
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.attention.backend_setup import warm_fa4_kernels
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.families.muse_glimmer import (
    MuseGlimmerLoss,
    configure_muse_glimmer_lora,
    find_frozen_muse_glimmer,
    muse_glimmer_loss_forward,
    runs_fa4_varlen_per_segment,
)
from halo.models.kernel_warmups import warm_registered_kernels
from halo.optimizers.adamw_bf16 import warm_adamw_bf16_kernels
from halo.trainers.parallelism.grad_clipping import (
    clip_coefficient,
    is_clipping_enabled,
    local_grad_norm_sq,
    local_grad_shards,
    require_l2,
    scale_shards_to_max_norm_,
    trainable_clip_params,
)
from halo.trainers.sft import DistributedSFTTrainer

logger = logging.getLogger(__name__)


def _warn_once_row_split_skip(trainer, skip_reason: str) -> None:
    if not getattr(trainer, "_warned_row_split_skip", False):
        trainer._warned_row_split_skip = True
        logger.warning(f"Skipping Muse Glimmer single-row split ({skip_reason}); running unsplit batch.")


def _muse_row_split_skip_reason(
    trainer,
    inputs: dict,
    labels: torch.Tensor | None,
    num_items_in_batch,
    *,
    return_outputs: bool,
    tree_plan,
) -> str | None:
    """Return why a multi-row Muse Glimmer training step cannot row-split, or ``None`` when eligible."""
    if return_outputs:
        return "return_outputs is True"
    if trainer.label_smoother is not None:
        return "label_smoother is active"
    if trainer.compute_loss_func is not None:
        return "custom compute_loss_func is set"
    if tree_plan is not None:
        return "tree attention is active"
    if not trainer.is_in_train:
        return "not in training loop"
    if trainer.accelerator.num_processes != 1:
        return f"multi-process run ({trainer.accelerator.num_processes} processes)"
    if trainer.accelerator.scaler is not None:
        return "GradScaler is active"
    if trainer.is_deepspeed_enabled:
        return "DeepSpeed is enabled"
    if trainer.aux_loss_enabled:
        return "router aux_loss is enabled"
    if trainer.accelerator.gradient_accumulation_steps != 1:
        return f"accelerator gradient accumulation ({trainer.accelerator.gradient_accumulation_steps} steps)"
    if trainer.current_gradient_accumulation_steps != 1 and num_items_in_batch is None:
        return "gradient accumulation without num_items_in_batch"
    ids = inputs.get("input_ids")
    if not torch.is_tensor(labels) or labels.shape != ids.shape:
        return "labels missing or shape mismatch"
    if "cu_seq_lens_q" in inputs or "cu_seq_lens_k" in inputs:
        return "packed varlen cu_seq_lens present"
    if any(
        inputs.get(k) is not None for k in ("pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw")
    ):
        return "multimodal vision inputs present"
    return None


@torch.no_grad()
def _record_fused_loss_metrics(trainer, outputs, labels) -> None:
    """The two fractions the base trainer's loss metrics cannot read off the fused frozen-head loss, which returns
    correct-token and entropy sums in place of logits."""
    if isinstance(outputs, MuseGlimmerLoss):
        metrics = trainer._loss_metrics["train" if trainer.model.training else "eval"]
        tokens = labels[:, 1:].ne(LABEL_IGNORE_INDEX).sum()
        metrics.fraction("mean_token_accuracy", outputs.correct_tokens, tokens)
        metrics.fraction("entropy", outputs.entropy_sum, tokens)


def _collect_cpu_sideband(inputs: dict) -> dict | None:
    """Inspect CPU batch tensors before H2D transfer to avoid mid-step GPU->CPU syncs (mask, RoPE arange,
    parked embedding gather, and valid counts). Leaves ``inputs`` untouched."""
    if not isinstance(inputs, dict):
        return None
    cpu_ids = inputs.get("input_ids")
    if not (torch.is_tensor(cpu_ids) and cpu_ids.device.type == "cpu" and cpu_ids.ndim == 2):
        return None
    bsz = cpu_ids.shape[0]
    meta: dict = {"cpu_ids": cpu_ids}
    cpu_mask = inputs.get("attention_mask")
    if torch.is_tensor(cpu_mask) and cpu_mask.device.type == "cpu" and cpu_mask.shape == cpu_ids.shape:
        meta["all_ones_mask"] = bool((cpu_mask == 1).all().item())
    cpu_pos = inputs.get("position_ids")
    if torch.is_tensor(cpu_pos) and cpu_pos.device.type == "cpu" and cpu_pos.ndim == 2:
        arange = torch.arange(cpu_pos.size(-1), dtype=cpu_pos.dtype)
        is_arange = bool(torch.equal(cpu_pos, arange.unsqueeze(0).expand_as(cpu_pos)))
        meta["is_arange_pos"] = is_arange
        row_no_restart = (
            (True,) * bsz
            if is_arange or cpu_pos.size(-1) <= 1
            else tuple(bool(x) for x in (~(cpu_pos[:, 1:] <= cpu_pos[:, :-1]).any(dim=1)).tolist())
        )
        if len(row_no_restart) == 1:
            row_no_restart *= bsz  # one position row broadcast over the batch
        meta["no_restart"] = True if bsz != 1 else row_no_restart[0]
        if len(row_no_restart) == bsz:
            meta["row_no_restart"] = row_no_restart
    cpu_labels = inputs.get("labels")
    if (
        torch.is_tensor(cpu_labels)
        and cpu_labels.device.type == "cpu"
        and cpu_labels.ndim == 2
        and cpu_labels.shape == cpu_ids.shape
    ):
        meta["cpu_labels"] = cpu_labels
        meta["row_valid"] = tuple(int(x) for x in (cpu_labels[:, 1:] != LABEL_IGNORE_INDEX).sum(dim=1).tolist())
    return meta


def _stamp_gpu_sideband(prepared: dict, meta: dict | None) -> None:
    """Attach version-guarded metadata memos onto freshly transferred GPU tensors without altering ``prepared`` keys."""
    if not meta or not isinstance(prepared, dict):
        return
    ids = prepared.get("input_ids")
    if "cpu_ids" in meta and torch.is_tensor(ids) and ids.is_cuda:
        ids._halo_cpu_ids = (ids._version, meta["cpu_ids"])
    mask = prepared.get("attention_mask")
    if "all_ones_mask" in meta and torch.is_tensor(mask):
        mask._halo_all_ones = (mask._version, meta["all_ones_mask"])
    pos = prepared.get("position_ids")
    if "is_arange_pos" in meta and torch.is_tensor(pos):
        pos._halo_is_arange = (pos._version, meta["is_arange_pos"])
        pos._halo_no_restart = (pos._version, meta["no_restart"])
        if "row_no_restart" in meta:
            pos._halo_row_no_restart = (pos._version, meta["row_no_restart"])
    labels = prepared.get("labels")
    if torch.is_tensor(labels):
        if "cpu_labels" in meta and labels.is_cuda:
            labels._halo_cpu_labels = (labels._version, meta["cpu_labels"])
        if "row_valid" in meta:
            labels._halo_row_valid = (labels._version, meta["row_valid"])


def _warm_fa4_segment_kernels(trainer) -> None:
    """A packed single-GPU run on a device whose direct path runs each segment of a multi-segment batch as a dense FA4
    call (:func:`runs_fa4_varlen_per_segment`) warms FA4's dense and varlen kernels, forward and backward, at load:
    below world 2 the loader warms no FA4 kernel (``_warm_then_join``), and they would compile at the first step."""
    args = trainer.args
    dtype = torch.bfloat16 if args.bf16 else torch.float16 if args.fp16 else None
    if (
        trainer.parallelism_config.world_size == args.n_gpu == 1
        and (args.packing or args.padding_free)
        and dtype is not None
        and torch.cuda.is_available()
        and runs_fa4_varlen_per_segment(torch.cuda.current_device())
    ):
        # The trainer has seeded the CUDA generator, which LoRA dropout draws from: the random inputs leave it as is.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            warm_fa4_kernels(trainer.model, dtype=dtype)


class MuseGlimmerSFTTrainer(DistributedSFTTrainer):
    """``DistributedSFTTrainer`` for a single-GPU LoRA run on a frozen Muse Glimmer: the selective-recompute planner
    with its packed projections, the fused frozen-head loss with its kernel warm-ups, zero-sync CPU batch metadata,
    and adaptive micro-batch row splitting. Each gate is checked once in ``__init__`` and a run that fails one trains
    as the base trainer does."""

    _use_muse_glimmer_loss = False
    _muse_glimmer_recompute = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.parallelism_config.world_size == self.args.n_gpu == 1 and not self.args.torch_compile:
            gc_kwargs = self.args.gradient_checkpointing_kwargs or {}
            self._muse_glimmer_recompute = configure_muse_glimmer_lora(
                self.model,
                gradient_checkpointing=self.args.gradient_checkpointing
                and not gc_kwargs.get("use_reentrant")
                and not gc_kwargs.get("offload"),
            )
            if self._muse_glimmer_recompute is not None:
                self.add_callback(self._muse_glimmer_recompute)

        self._use_muse_glimmer_loss = (
            type(self) is MuseGlimmerSFTTrainer
            and self.parallelism_config.world_size == self.args.n_gpu == 1
            and self.args.bf16
            and not self.args.use_liger_kernel
            and self.args.loss_type == "nll"
            and not (self.args.packing or self.args.padding_free or self.aux_loss_enabled or self.LOSS_READS_LOGITS)
            and self.compute_metrics is None
            and self.preprocess_logits_for_metrics is None
            and find_frozen_muse_glimmer(self.model) is not None
        )
        if self._use_muse_glimmer_loss or self._muse_glimmer_recompute is not None:
            warm_registered_kernels(self.model)
            _ = warm_adamw_bf16_kernels
        _warm_fa4_segment_kernels(self)
        if self.parallelism_config.world_size == self.args.n_gpu == 1 and self.accelerator.scaler is None:
            self._install_single_gpu_deferred_clip()
        if self._muse_glimmer_recompute is not None and isinstance(self.model, PeftModel):
            self._install_fast_trainable_zero_grad(self.model)

    def _install_fast_trainable_zero_grad(self, model: torch.nn.Module) -> None:
        """Avoid walking thousands of frozen 30B base modules on every ``model.zero_grad(set_to_none=True)``."""
        trainable = tuple(p for p in model.parameters() if p.requires_grad)
        if not trainable:
            return
        orig_zero_grad = model.zero_grad

        def fast_zero_grad(set_to_none: bool = True) -> None:
            if set_to_none:
                for p in trainable:
                    p.grad = None
                return
            orig_zero_grad(set_to_none=False)

        model.zero_grad = fast_zero_grad

    def _install_single_gpu_deferred_clip(self) -> None:
        """Replace ``accelerator.clip_grad_norm_`` on single-GPU runs so ``AdamWBF16`` folds the clip coefficient into
        its fused update (eliminating the full-model ``torch._foreach_mul_`` read+write pass) and computes the L2 norm
        in a single fused Triton launch when all gradients share one contiguous CUDA dtype."""
        base_clip = self.accelerator.clip_grad_norm_

        def single_gpu_clip_grad_norm_(parameters, max_norm, norm_type=2) -> torch.Tensor:
            if norm_type != 2 or self.accelerator.scaler is not None:
                return base_clip(parameters, max_norm, norm_type=norm_type)
            require_l2(norm_type, "Single-GPU")
            params = trainable_clip_params(parameters)
            if not params:
                return torch.tensor(0.0, device=self.args.device)
            shards = local_grad_shards(params)
            if not shards:
                return torch.tensor(0.0, device=params[0].device)
            deferred = self._grad_scale_deferring_optimizer(params)
            total_norm = None
            if deferred is not None and hasattr(deferred, "compute_grad_l2_norm"):
                total_norm = deferred.compute_grad_l2_norm(shards)
            if total_norm is None:
                total_norm = local_grad_norm_sq(shards, device=shards[0].device).sqrt()
            if not is_clipping_enabled(max_norm):
                return total_norm
            if deferred is not None:
                deferred.defer_grad_scale(clip_coefficient(float(max_norm), total_norm))
            else:
                scale_shards_to_max_norm_(shards, float(max_norm), total_norm)
            return total_norm

        self.accelerator.clip_grad_norm_ = single_gpu_clip_grad_norm_

    def _prepare_inputs(self, inputs):
        meta = _collect_cpu_sideband(inputs) if (self._use_muse_glimmer_loss or self._muse_glimmer_recompute) else None
        prepared = super()._prepare_inputs(inputs)
        _stamp_gpu_sideband(prepared, meta)
        return prepared

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        recompute = self._muse_glimmer_recompute
        if recompute is None and not self._use_muse_glimmer_loss:
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )
        # The planner and the fused loss read the inputs as the base ``compute_loss`` hands them on (``use_cache`` off,
        # no ``_prediction_loss_only``): ``for_batch`` keys its rope cache on ``use_cache`` and the loss gate refuses
        # extra keys.
        prepared = {**{k: v for k, v in inputs.items() if k != "_prediction_loss_only"}, "use_cache": False}
        tree_plan = prepared.get(TREE_ATTENTION_KEY)
        labels = prepared.get("labels")
        muse_loss = nullcontext()
        unit_grad_out = False
        if (
            self._use_muse_glimmer_loss
            and not return_outputs
            and self.label_smoother is None
            and self.compute_loss_func is None
        ):
            # Muse Glimmer opts out of token counts, so a one-microbatch window also qualifies.
            unit_grad_out = (
                self.is_in_train
                and self.accelerator.num_processes == 1
                and self.accelerator.scaler is None
                and self.accelerator.gradient_accumulation_steps == 1
                and not self.is_deepspeed_enabled
                and (
                    self.current_gradient_accumulation_steps == 1
                    or (
                        self.loss_is_scaled_for_ga is not False
                        and self.model_accepts_loss_kwargs
                        and num_items_in_batch is not None
                    )
                )
            )
            muse_loss = muse_glimmer_loss_forward(
                model,
                prepared,
                num_items_in_batch,
                model_accepts_loss_kwargs=self.model_accepts_loss_kwargs,
                unit_grad_out=unit_grad_out,
            )
        ids = prepared.get("input_ids")
        if (
            self._use_muse_glimmer_loss
            and recompute is not None
            and model.training
            and torch.is_tensor(ids)
            and ids.ndim == 2
            and ids.shape[0] > 1
            and sft_row_split()
        ):
            skip_reason = _muse_row_split_skip_reason(
                self, prepared, labels, num_items_in_batch, return_outputs=return_outputs, tree_plan=tree_plan
            )
            if skip_reason is None:
                bsz, seq_len = ids.shape
                override = sft_row_split_target_tokens_override()
                target_tokens = recompute.recommended_row_split_target_tokens() if override is None else override
                chunk_bsz = min(bsz, max(1, target_tokens // max(seq_len, 1)))
                if chunk_bsz < bsz:
                    rv_memo = getattr(labels, "_halo_row_valid", None)
                    if rv_memo is not None and rv_memo[0] == labels._version:
                        row_valid = rv_memo[1]
                    else:
                        row_valid = tuple(int(x) for x in (labels[:, 1:] != LABEL_IGNORE_INDEX).sum(dim=1).tolist())
                    total_valid = (
                        sum(row_valid)
                        if num_items_in_batch is None
                        else int(
                            num_items_in_batch.item() if torch.is_tensor(num_items_in_batch) else num_items_in_batch
                        )
                    )
                    if total_valid > 0 and all(v > 0 for v in row_valid):
                        return self._split_rows_loss(
                            model, prepared, recompute, total_valid, row_valid, unit_grad_out, chunk_bsz=chunk_bsz
                        )
                    skip_reason = "a row has zero valid labels"
                    _warn_once_row_split_skip(self, skip_reason)
            else:
                _warn_once_row_split_skip(self, skip_reason)
        with (
            recompute.for_batch(prepared, self.state.global_step)
            if recompute is not None and model.training
            else nullcontext(),
            muse_loss,
        ):
            loss, outputs = super().compute_loss(
                model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
            )
        _record_fused_loss_metrics(self, outputs, labels)
        return (loss, outputs) if return_outputs else loss

    def _split_rows_loss(
        self,
        model,
        prepared,
        recompute,
        total_valid: int,
        row_valid: tuple[int, ...],
        unit_grad_out: bool,
        *,
        chunk_bsz: int = 1,
    ):
        """Run a multi-row micro-batch in ``chunk_bsz``-row slices, each slice's loss divided by the whole batch's
        valid tokens: every slice but the last is back-propagated here so its graph is freed, and the last slice's
        loss plus the detached sum of the others goes back for the trainer's own backward."""
        ids = prepared["input_ids"]
        bsz = ids.shape[0]
        cpu_ids_memo = getattr(ids, "_halo_cpu_ids", None)
        cpu_ids = cpu_ids_memo[1] if (cpu_ids_memo is not None and cpu_ids_memo[0] == ids._version) else None
        mask = prepared.get("attention_mask")
        mask_memo = getattr(mask, "_halo_all_ones", None) if torch.is_tensor(mask) else None
        mask_all_ones = mask_memo[1] if (mask_memo is not None and mask_memo[0] == mask._version) else None
        pos = prepared.get("position_ids")
        pos_arange_memo = getattr(pos, "_halo_is_arange", None) if torch.is_tensor(pos) else None
        pos_is_arange = (
            pos_arange_memo[1] if (pos_arange_memo is not None and pos_arange_memo[0] == pos._version) else None
        )
        pos_row_nr_memo = getattr(pos, "_halo_row_no_restart", None) if torch.is_tensor(pos) else None
        pos_row_no_restart = (
            pos_row_nr_memo[1] if (pos_row_nr_memo is not None and pos_row_nr_memo[0] == pos._version) else None
        )
        labels = prepared.get("labels")
        cpu_labels_memo = getattr(labels, "_halo_cpu_labels", None) if torch.is_tensor(labels) else None
        cpu_labels = (
            cpu_labels_memo[1] if (cpu_labels_memo is not None and cpu_labels_memo[0] == labels._version) else None
        )

        ranges = [(start, min(start + chunk_bsz, bsz)) for start in range(0, bsz, chunk_bsz)]
        detached_sum = None
        for idx, (start, end) in enumerate(ranges):
            chunk = {
                k: v[start:end] if torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == bsz else v
                for k, v in prepared.items()
            }
            if cpu_ids is not None and chunk["input_ids"].is_cuda:
                chunk["input_ids"]._halo_cpu_ids = (chunk["input_ids"]._version, cpu_ids[start:end])
            if cpu_labels is not None and torch.is_tensor(chunk.get("labels")) and chunk["labels"].is_cuda:
                cl = chunk["labels"]
                cl._halo_cpu_labels = (cl._version, cpu_labels[start:end])
            if mask_all_ones is not None and torch.is_tensor(chunk.get("attention_mask")):
                cm = chunk["attention_mask"]
                cm._halo_all_ones = (cm._version, mask_all_ones)
            if pos_is_arange is not None and torch.is_tensor(chunk.get("position_ids")):
                cp = chunk["position_ids"]
                cp._halo_is_arange = (cp._version, pos_is_arange)
                if pos_is_arange or (end - start) != 1:
                    cp._halo_no_restart = (cp._version, True)
                elif pos_row_no_restart is not None:
                    cp._halo_no_restart = (cp._version, pos_row_no_restart[start])

            chunk_muse_loss = muse_glimmer_loss_forward(
                model,
                chunk,
                None,
                model_accepts_loss_kwargs=self.model_accepts_loss_kwargs,
                unit_grad_out=unit_grad_out,
                fixed_num_items_in_batch=total_valid,
            )
            with (
                recompute.for_batch(chunk, self.state.global_step, allow_cuda_graph=len(ranges) <= 1),
                chunk_muse_loss,
            ):
                chunk_loss, chunk_outputs = super().compute_loss(
                    model, chunk, return_outputs=True, num_items_in_batch=None
                )
            if not isinstance(chunk_outputs, MuseGlimmerLoss):
                # The fused head declined the slice (a row restarts its positions): stock CE averaged its own labels.
                chunk_loss = chunk_loss * (sum(row_valid[start:end]) / total_valid)
            _record_fused_loss_metrics(self, chunk_outputs, chunk["labels"])
            if idx < len(ranges) - 1:
                self.accelerator.backward(chunk_loss)
                detached_sum = chunk_loss.detach() if detached_sum is None else detached_sum + chunk_loss.detach()
        return chunk_loss if detached_sum is None else chunk_loss + detached_sum


def _holds_muse_glimmer(model) -> bool:
    return (
        type(model.get_base_model() if isinstance(model, PeftModel) else model) is MuseGlimmerForConditionalGeneration
    )


def resolve_sft_trainer_cls(model, base_cls: type[DistributedSFTTrainer] = DistributedSFTTrainer):
    """Return ``MuseGlimmerSFTTrainer`` when ``model`` wraps a Muse Glimmer model, otherwise ``base_cls``."""
    return MuseGlimmerSFTTrainer if _holds_muse_glimmer(model) else base_cls
