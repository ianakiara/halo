"""CPU parity check for single-row microbatch splitting in SFT loss/gradient accumulation."""

from __future__ import annotations

import logging
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.entrypoints import muse_glimmer_sft
from halo.entrypoints.muse_glimmer_sft import (
    MuseGlimmerSFTTrainer,
    _muse_row_split_skip_reason,
    _warn_once_row_split_skip,
)
from halo.env import env_pinned, sft_row_split
from halo.models.families import muse_glimmer
from halo.models.families.muse_glimmer import MuseGlimmerLoss
from halo.trainers.sft import DistributedSFTTrainer


def test_sft_row_split_env_flag() -> None:
    with env_pinned("HALO_SFT_ROW_SPLIT", "0"):
        assert not sft_row_split()
    with env_pinned("HALO_SFT_ROW_SPLIT", "1"):
        assert sft_row_split()


def test_sft_row_split_matches_batched_loss_and_gradients() -> None:
    torch.manual_seed(0)
    bsz, seq, hidden, vocab = 4, 16, 24, 32
    base_model = nn.Sequential(nn.Embedding(vocab, hidden), nn.Linear(hidden, vocab, bias=False))
    split_model = nn.Sequential(nn.Embedding(vocab, hidden), nn.Linear(hidden, vocab, bias=False))
    split_model.load_state_dict(base_model.state_dict())

    input_ids = torch.randint(0, vocab, (bsz, seq))
    labels = input_ids.clone()
    labels[0, :3] = -100
    labels[1, :9] = -100
    labels[2, :1] = -100
    labels[3, :12] = -100

    logits_full = base_model(input_ids)
    shift_logits = logits_full[:, :-1, :].reshape(-1, vocab)
    shift_labels = labels[:, 1:].reshape(-1)
    total_valid = int((shift_labels != -100).sum().item())
    loss_full = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100, reduction="sum") / total_valid
    loss_full.backward()

    detached_sum = None
    for row_idx in range(bsz):
        row_ids = input_ids[row_idx : row_idx + 1]
        row_labels = labels[row_idx : row_idx + 1]
        row_logits = split_model(row_ids)
        chunk_loss = (
            F.cross_entropy(
                row_logits[:, :-1, :].reshape(-1, vocab),
                row_labels[:, 1:].reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            / total_valid
        )
        if row_idx < bsz - 1:
            chunk_loss.backward()
            detached_sum = chunk_loss.detach() if detached_sum is None else detached_sum + chunk_loss.detach()
        else:
            loss_split = chunk_loss + detached_sum
            loss_split.backward()

    torch.testing.assert_close(loss_split, loss_full, atol=1e-6, rtol=1e-5)
    for (name, p_full), (_, p_split) in zip(
        base_model.named_parameters(), split_model.named_parameters(), strict=True
    ):
        assert p_full.grad is not None and p_split.grad is not None, name
        torch.testing.assert_close(p_split.grad, p_full.grad, atol=1e-6, rtol=1e-5)


def test_sft_row_split_skip_reason_reports_uneligible_batches() -> None:
    trainer = SimpleNamespace(
        label_smoother=None,
        compute_loss_func=None,
        is_in_train=True,
        accelerator=SimpleNamespace(num_processes=1, scaler=None, gradient_accumulation_steps=1),
        is_deepspeed_enabled=False,
        aux_loss_enabled=False,
        current_gradient_accumulation_steps=1,
    )
    ids = torch.zeros((2, 8), dtype=torch.long)
    labels = ids.clone()
    assert (
        _muse_row_split_skip_reason(trainer, {"input_ids": ids}, labels, None, return_outputs=False, tree_plan=None)
        is None
    )
    assert "cu_seq_lens" in (
        _muse_row_split_skip_reason(
            trainer,
            {"input_ids": ids, "cu_seq_lens_q": torch.tensor([0, 8, 16])},
            labels,
            None,
            return_outputs=False,
            tree_plan=None,
        )
        or ""
    )
    assert "vision" in (
        _muse_row_split_skip_reason(
            trainer,
            {"input_ids": ids, "pixel_values": torch.zeros((1, 3, 4, 4))},
            labels,
            None,
            return_outputs=False,
            tree_plan=None,
        )
        or ""
    )


def test_sft_row_split_warns_once_when_row_has_no_valid_labels(caplog) -> None:
    trainer = SimpleNamespace(_warned_row_split_skip=False)
    labels = torch.tensor([[1, 2, 3, 4], [-100, -100, -100, -100]])
    with caplog.at_level(logging.WARNING, logger="halo.entrypoints.muse_glimmer_sft"):
        for _ in range(2):
            row_valid = (labels[:, 1:] != -100).sum(dim=1)
            if not bool((row_valid > 0).all().item()):
                _warn_once_row_split_skip(trainer, "a row has zero valid labels")
    matches = [r.message for r in caplog.records if "Skipping Muse Glimmer single-row split" in r.message]
    assert len(matches) == 1
    assert "zero valid labels" in matches[0]


def _split_unit_loss(monkeypatch, position_ids, row_valid, chunk_bsz, num_items_in_batch=None):
    """The trainer's ``compute_loss`` splitting a batch whose every label token costs 1 into ``chunk_bsz``-row slices,
    through the real sideband memos and restart check: the fused head (stood in) takes a slice unless that check
    refuses it, and the stock loss then averages the slice's own labels. ``num_items_in_batch`` is the label count of
    an accumulation window; without one, the step accumulates nothing. Returns the loss, its gradient and, per slice,
    whether the fused head took it."""
    bsz, seq = len(row_valid), position_ids.shape[-1]
    labels = torch.full((bsz, seq), -100)
    for row, valid in enumerate(row_valid):
        labels[row, 1 : 1 + valid] = 1
    inputs = {"input_ids": torch.zeros((bsz, seq), dtype=torch.long), "labels": labels, "position_ids": position_ids}
    muse_glimmer_sft._stamp_gpu_sideband(inputs, muse_glimmer_sft._collect_cpu_sideband(inputs))
    weight = torch.ones((), requires_grad=True)
    fused, normalizer = [], {}

    @contextmanager
    def loss_gate(model, chunk, num_items_in_batch, *, fixed_num_items_in_batch=None, **kwargs):
        takes = muse_glimmer._no_position_restarts(chunk["position_ids"], chunk["input_ids"].size(0))
        fused.append(takes)
        normalizer["total"] = fixed_num_items_in_batch if takes else None
        yield

    def unit_loss(self, model, chunk, return_outputs=False, num_items_in_batch=None):
        tokens = (chunk["labels"][:, 1:] != -100).sum()
        if normalizer["total"] is None:
            loss = weight * tokens / tokens
            return loss, {"loss": loss}
        loss = weight * tokens / normalizer["total"]
        return loss, MuseGlimmerLoss(loss, tokens, torch.zeros(()))

    monkeypatch.setattr(muse_glimmer_sft, "muse_glimmer_loss_forward", loss_gate)
    monkeypatch.setattr(muse_glimmer_sft, "_record_fused_loss_metrics", lambda *args: None)
    monkeypatch.setattr(DistributedSFTTrainer, "compute_loss", unit_loss)
    monkeypatch.setenv("HALO_SFT_ROW_SPLIT", "1")
    monkeypatch.setenv("HALO_SFT_ROW_SPLIT_TARGET_TOKENS", str(chunk_bsz * seq))
    trainer = object.__new__(MuseGlimmerSFTTrainer)
    trainer.__dict__.update(
        _muse_glimmer_recompute=SimpleNamespace(for_batch=lambda chunk, step, allow_cuda_graph=True: nullcontext()),
        _use_muse_glimmer_loss=True,
        label_smoother=None,
        compute_loss_func=None,
        is_in_train=True,
        accelerator=SimpleNamespace(
            num_processes=1, scaler=None, gradient_accumulation_steps=1, backward=lambda loss: loss.backward()
        ),
        is_deepspeed_enabled=False,
        aux_loss_enabled=False,
        current_gradient_accumulation_steps=1 if num_items_in_batch is None else 2,
        loss_is_scaled_for_ga=True,
        model_accepts_loss_kwargs=True,
        state=SimpleNamespace(global_step=0),
    )
    loss = trainer.compute_loss(SimpleNamespace(training=True), inputs, num_items_in_batch=num_items_in_batch)
    loss.backward()
    return loss.item(), weight.grad.item(), fused


def test_a_slice_the_fused_head_declines_keeps_the_whole_batch_normalizer(monkeypatch) -> None:
    # Row 1 restarts its positions, so its one-row slice runs the stock loss; unit token losses average to 1.
    position_ids = torch.tensor([[0, 1, 2, 3, 4, 5], [0, 1, 2, 0, 1, 2]])
    loss, grad, fused = _split_unit_loss(monkeypatch, position_ids, (3, 2), chunk_bsz=1)
    assert fused == [True, False]
    assert loss == pytest.approx(1.0) and grad == pytest.approx(1.0)


def test_a_slice_the_fused_head_declines_takes_the_accumulation_windows_label_count(monkeypatch) -> None:
    # The window holds 10 label tokens, this micro-batch 5: each slice is its unit losses over 10, declined or not.
    position_ids = torch.tensor([[0, 1, 2, 3, 4, 5], [0, 1, 2, 0, 1, 2]])
    loss, grad, fused = _split_unit_loss(monkeypatch, position_ids, (3, 2), 1, num_items_in_batch=torch.tensor(10))
    assert fused == [True, False]
    assert loss == pytest.approx(0.5) and grad == pytest.approx(0.5)


@pytest.mark.parametrize("positions, singleton_fused", [([5, 6, 7, 8], True), ([0, 1, 0, 1], False)])
def test_one_position_row_broadcast_over_the_batch_flags_every_row(monkeypatch, positions, singleton_fused) -> None:
    position_ids = torch.tensor([positions])
    meta = muse_glimmer_sft._collect_cpu_sideband(
        {"input_ids": torch.zeros((3, 4), dtype=torch.long), "position_ids": position_ids}
    )
    assert meta["row_no_restart"] == (singleton_fused,) * 3
    # A two-row slice, then the third row alone.
    loss, grad, fused = _split_unit_loss(monkeypatch, position_ids, (1, 2, 3), chunk_bsz=2)
    assert fused == [True, singleton_fused]
    assert loss == pytest.approx(1.0) and grad == pytest.approx(1.0)


@pytest.mark.parametrize("accelerator_steps, unit_grad_out", [(1, True), (2, False)])
def test_accelerator_gradient_accumulation_keeps_the_fused_loss_off_the_unit_gradient(
    monkeypatch, accelerator_steps, unit_grad_out
) -> None:
    # The Accelerator divides the loss by its own accumulation steps in backward, so the gradient is not 1.
    seen = {}

    @contextmanager
    def loss_gate(model, inputs, num_items_in_batch, *, unit_grad_out, **kwargs):
        seen["unit_grad_out"] = unit_grad_out
        yield

    monkeypatch.setattr(muse_glimmer_sft, "muse_glimmer_loss_forward", loss_gate)
    monkeypatch.setattr(
        DistributedSFTTrainer, "compute_loss", lambda self, model, inputs, **kwargs: (torch.zeros(()), {})
    )
    trainer = object.__new__(MuseGlimmerSFTTrainer)
    trainer.__dict__.update(
        _use_muse_glimmer_loss=True,
        label_smoother=None,
        compute_loss_func=None,
        is_in_train=True,
        accelerator=SimpleNamespace(num_processes=1, scaler=None, gradient_accumulation_steps=accelerator_steps),
        is_deepspeed_enabled=False,
        current_gradient_accumulation_steps=1,
        model_accepts_loss_kwargs=True,
        state=SimpleNamespace(global_step=0),
    )
    ids = torch.zeros((1, 4), dtype=torch.long)
    trainer.compute_loss(SimpleNamespace(training=True), {"input_ids": ids, "labels": ids.clone()})
    assert seen["unit_grad_out"] is unit_grad_out


@pytest.mark.parametrize(
    "packing, padding_free, capability, world_size, bf16, fp16, warmed",
    [
        (True, False, (12, 0), 1, True, False, torch.bfloat16),
        (False, True, (12, 0), 1, False, True, torch.float16),
        (False, False, (12, 0), 1, True, False, None),
        (True, False, (12, 1), 1, True, False, None),
        (True, False, (10, 0), 1, True, False, None),
        (True, False, (12, 0), 2, True, False, None),
        (True, False, (12, 0), 1, False, False, None),
    ],
    ids=["packed-sm120", "padding-free-fp16", "unpacked", "sm121", "sm100", "two-gpus", "fp32"],
)
def test_a_packed_single_gpu_sm120_run_warms_fa4_at_load(
    monkeypatch, packing, padding_free, capability, world_size, bf16, fp16, warmed
) -> None:
    warmups, forks = [], []

    @contextmanager
    def fork_rng(devices):
        forks.append(("enter", devices))
        yield
        forks.append(("exit", devices))

    monkeypatch.setattr(torch.random, "fork_rng", fork_rng)
    monkeypatch.setattr(
        muse_glimmer_sft, "warm_fa4_kernels", lambda model, *, dtype: warmups.append((model, dtype, list(forks)))
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    model = object()
    trainer = SimpleNamespace(
        model=model,
        parallelism_config=SimpleNamespace(world_size=world_size),
        args=SimpleNamespace(n_gpu=world_size, packing=packing, padding_free=padding_free, bf16=bf16, fp16=fp16),
    )
    muse_glimmer_sft._warm_fa4_segment_kernels(trainer)
    # The warm-up's random inputs run inside a fork of the seeded CUDA generator.
    assert warmups == ([] if warmed is None else [(model, warmed, [("enter", [0])])])
    assert forks == ([] if warmed is None else [("enter", [0]), ("exit", [0])])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
