"""CPU end-to-end tests for native Halo BricksSFTTrainer and SFTScriptArguments."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from trl import SFTConfig

from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from halo.distributed.parallelism_config import ParallelismConfig
from halo.entrypoints.data_setup import disable_trl_dataset_prep
from halo.models import bounded_reft_adapter as bricks_adapter
from halo.trainers.bounded_reft_sft import (
    BricksEncodedDataset,
    BricksSFTTrainer,
    attach_bricks_to_policy,
    bricks_collate_fn,
    encode_bricks_rows,
    reject_unsupported_bricks_sft_options,
)
from scripts.ft_nemotron_bounded_reft.train_nemotron_bounded_reft import build_tiny_nemotron_model, build_tiny_sql_rows


def test_sft_script_arguments_bricks_defaults_and_validation() -> None:
    default_args = SFTScriptArguments(dataset=["dummy"])
    assert default_args.bricks_enabled is False

    valid = SFTScriptArguments(
        dataset=["dummy"],
        bricks_enabled=True,
        bricks_layers=[5, 12, 19],
        bricks_rank=32,
        bricks_scale_mode="l2_learned",
        bricks_scale_alpha=0.12,
        bricks_kl_beta=0.18,
    )
    assert valid.bricks_enabled is True


def test_reject_unsupported_bricks_sft_options_enforces_moe_balancing_none() -> None:
    sft_cfg = SFTConfig(
        output_dir="/tmp/bricks-test",
        per_device_train_batch_size=1,
        packing=False,
        use_cpu=True,
        bf16=False,
    )
    model_cfg = ModelArguments(model_name_or_path="dummy/model", use_peft=False)

    # Stock SFT (bricks_enabled=False) is never rejected regardless of moe_balancing.
    stock_args = SFTScriptArguments(dataset=["dummy"], bricks_enabled=False, moe_balancing="auto")
    reject_unsupported_bricks_sft_options(stock_args, sft_cfg, model_cfg, token_run=False)

    # Valid BRICKS config with moe_balancing='none' passes.
    good_args = SFTScriptArguments(dataset=["dummy"], bricks_enabled=True, moe_balancing="none")
    reject_unsupported_bricks_sft_options(good_args, sft_cfg, model_cfg, token_run=False)

    # BRICKS with moe_balancing != 'none' fails closed so MoE router bias buffers cannot drift.
    for bad_balancing in ("auto", "aux_loss", "bias_update"):
        bad_args = SFTScriptArguments(dataset=["dummy"], bricks_enabled=True, moe_balancing=bad_balancing)
        with pytest.raises(ValueError, match="moe_balancing='none'"):
            reject_unsupported_bricks_sft_options(bad_args, sft_cfg, model_cfg, token_run=False)

    # BRICKS with packing=True, use_peft=True, token_run=True, or batch_size > 1 also fails closed.
    with pytest.raises(ValueError, match="packing=False"):
        reject_unsupported_bricks_sft_options(
            good_args,
            SFTConfig(
                output_dir="/tmp/bricks-test",
                per_device_train_batch_size=1,
                packing=True,
                use_cpu=True,
                bf16=False,
            ),
            model_cfg,
            token_run=False,
        )
    with pytest.raises(ValueError, match="use_peft=False"):
        reject_unsupported_bricks_sft_options(
            good_args,
            sft_cfg,
            ModelArguments(model_name_or_path="dummy/model", use_peft=True),
            token_run=False,
        )
    with pytest.raises(ValueError, match="token_sources=None"):
        reject_unsupported_bricks_sft_options(good_args, sft_cfg, model_cfg, token_run=True)
    with pytest.raises(ValueError, match="per_device_train_batch_size=1"):
        reject_unsupported_bricks_sft_options(
            good_args,
            SFTConfig(
                output_dir="/tmp/bricks-test",
                per_device_train_batch_size=2,
                packing=False,
                use_cpu=True,
                bf16=False,
            ),
            model_cfg,
            token_run=False,
        )

    class _FakeDistArgs:
        def __init__(self, pp: int) -> None:
            self.pipeline_parallel_size = pp

    # BRICKS refuses pipeline_parallel_size > 1 and resume_from_checkpoint cleanly up front.
    reject_unsupported_bricks_sft_options(good_args, sft_cfg, model_cfg, _FakeDistArgs(1), token_run=False)
    with pytest.raises(ValueError, match="pipeline_parallel_size > 1"):
        reject_unsupported_bricks_sft_options(good_args, sft_cfg, model_cfg, _FakeDistArgs(2), token_run=False)
    with pytest.raises(ValueError, match="resume_from_checkpoint"):
        reject_unsupported_bricks_sft_options(
            good_args,
            SFTConfig(
                output_dir="/tmp/bricks-test",
                per_device_train_batch_size=1,
                packing=False,
                resume_from_checkpoint="/tmp/some-ckpt",
                use_cpu=True,
                bf16=False,
            ),
            model_cfg,
            _FakeDistArgs(1),
            token_run=False,
        )
    with pytest.raises(ValueError, match="mtp_loss_weight"):
        bad_mtp = SFTScriptArguments(dataset=["dummy"], bricks_enabled=True, moe_balancing="none", mtp_loss_weight=0.3)
        reject_unsupported_bricks_sft_options(bad_mtp, sft_cfg, model_cfg, token_run=False)


def test_halo_bricks_sft_trainer_end_to_end_tiny_cpu(tmp_path: Path) -> None:
    model, tokenizer = build_tiny_nemotron_model(num_layers=6, hidden_size=48, seed=11)
    rows = build_tiny_sql_rows()
    examples, stats = encode_bricks_rows(tokenizer, rows, max_seq_len=512, include_buggy=True)
    assert stats["encoded_rows"] == len(rows)
    assert stats["buggy_pairs"] == len(rows)

    # Snapshot untouched base prefill & cached decode logits for bit-identity verification after training
    sample_ids = torch.tensor([examples[0].ids[: examples[0].prompt_length]], dtype=torch.long)
    next_id = torch.tensor([[examples[0].ids[examples[0].prompt_length]]], dtype=torch.long)
    with torch.no_grad():
        base_pre = model(input_ids=sample_ids, use_cache=True)
        base_prefill = base_pre.logits.clone()
        base_decode = model(input_ids=next_id, past_key_values=base_pre.past_key_values, use_cache=True).logits.clone()

    model, params = attach_bricks_to_policy(
        model,
        layers=[1, 3, 5],
        rank=8,
        scale_mode="l2_learned",
        scale_alpha=0.15,
    )
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == sum(p.numel() for p in params)

    out_dir = tmp_path / "halo_bricks_run"
    sft_cfg = SFTConfig(
        output_dir=str(out_dir),
        max_steps=3,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        learning_rate=5e-3,
        warmup_steps=1,
        logging_steps=1,
        save_strategy="no",
        eval_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        use_cpu=True,
        bf16=False,
        fp16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=0,
        seed=17,
    )
    disable_trl_dataset_prep(sft_cfg)

    trainer = BricksSFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=BricksEncodedDataset(examples),
        processing_class=tokenizer,
        data_collator=bricks_collate_fn,
        parallelism_config=ParallelismConfig(),
        bricks_kl_beta=0.18,
        bricks_buggy_margin_weight=0.8,
        bricks_buggy_margin=0.6,
    )
    result = trainer.train()
    assert result.global_step == 3
    trainer.save_model(str(out_dir))

    # Verify compact brick.safetensors + brick_config.json saved cleanly (not full model weights)
    brick_file = out_dir / "brick.safetensors"
    cfg_file = out_dir / "brick_config.json"
    assert brick_file.is_file()
    assert cfg_file.is_file()
    assert not (out_dir / "model.safetensors").exists()

    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert cfg["layers"] == [1, 3, 5]
    assert cfg["rank"] == 8
    assert cfg["scale_mode"] == "l2_learned"
    assert cfg["global_step"] == 3
    assert cfg["sha256"] == bricks_adapter.file_sha256(brick_file)

    # Verify every attached BRICKS layer received real weight updates (B moved away from 0!)
    mount = bricks_adapter.get_mount(model)
    for idx_s, brick in mount.bricks.items():
        assert float(brick.B.detach().abs().max().item()) > 0.0, f"Layer {idx_s} B never updated!"

    # Verify strict 0.0 prompt drift (prefill untouched), adapted decode, and bit-exact OFF behavior
    model.eval()
    with torch.no_grad():
        bricks_adapter.set_decode_only(model)
        pre_after = model(input_ids=sample_ids, use_cache=True)
        assert torch.equal(pre_after.logits, base_prefill)
        dec_after = model(input_ids=next_id, past_key_values=pre_after.past_key_values, use_cache=True).logits
        assert not torch.allclose(dec_after, base_decode)
        bricks_adapter.set_disabled(model)
        off_after = model(input_ids=sample_ids, use_cache=True).logits
        assert torch.equal(off_after, base_prefill)


def test_bricks_sft_trainer_disk_space_budget_sizes_adapter_not_backbone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BricksSFTTrainer budgets compact BRICKS checkpoint bytes instead of the frozen 30B backbone."""
    import halo.trainers.bounded_reft_sft as bricks_sft_mod  # noqa: PLC0415

    model, tokenizer = build_tiny_nemotron_model(num_layers=4, hidden_size=48, seed=23)
    attach_bricks_to_policy(model, layers=[1, 3], rank=8, scale_mode="l2_learned", scale_alpha=0.10)
    examples, _ = encode_bricks_rows(tokenizer, build_tiny_sql_rows()[:2], max_seq_len=512, include_buggy=True)

    def _make_cfg(out_dir: Path) -> SFTConfig:
        cfg = SFTConfig(
            output_dir=str(out_dir),
            max_steps=1,
            per_device_train_batch_size=1,
            save_strategy="steps",
            save_steps=1,
            save_total_limit=4,
            save_only_model=True,
            eval_strategy="no",
            report_to="none",
            remove_unused_columns=False,
            use_cpu=True,
            bf16=False,
            fp16=False,
            dataloader_num_workers=0,
            seed=17,
        )
        disable_trl_dataset_prep(cfg)
        return cfg

    # 1 GB free is well above 5 compact BRICKS checkpoints (~340 MB with sidecar margin), so init passes.
    monkeypatch.setattr(bricks_sft_mod, "free_disk_bytes", lambda _path: 1_000_000_000)
    trainer = BricksSFTTrainer(
        model=model,
        args=_make_cfg(tmp_path / "ok_run"),
        train_dataset=BricksEncodedDataset(examples),
        processing_class=tokenizer,
        data_collator=bricks_collate_fn,
        parallelism_config=ParallelismConfig(),
    )
    assert trainer is not None

    # 10 MB free is genuinely below 5 BRICKS checkpoints, so the disk guard still fails closed with ENOSPC.
    monkeypatch.setattr(bricks_sft_mod, "free_disk_bytes", lambda _path: 10_000_000)
    with pytest.raises(ValueError, match="ENOSPC"):
        BricksSFTTrainer(
            model=model,
            args=_make_cfg(tmp_path / "enospc_run"),
            train_dataset=BricksEncodedDataset(examples),
            processing_class=tokenizer,
            data_collator=bricks_collate_fn,
            parallelism_config=ParallelismConfig(),
        )

    # Probe OSError is routed through reject_across_ranks as ValueError instead of hanging sibling ranks.
    def _raise_oserror(_path: str) -> int:
        raise OSError("statvfs unavailable")

    monkeypatch.setattr(bricks_sft_mod, "free_disk_bytes", _raise_oserror)
    with pytest.raises(ValueError, match="statvfs unavailable"):
        BricksSFTTrainer(
            model=model,
            args=_make_cfg(tmp_path / "oserror_run"),
            train_dataset=BricksEncodedDataset(examples),
            processing_class=tokenizer,
            data_collator=bricks_collate_fn,
            parallelism_config=ParallelismConfig(),
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
