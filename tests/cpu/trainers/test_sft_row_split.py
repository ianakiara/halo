"""CPU parity check for single-row microbatch splitting in SFT loss/gradient accumulation."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.entrypoints.muse_glimmer_sft import _muse_row_split_skip_reason, _warn_once_row_split_skip
from halo.env import env_pinned, sft_row_split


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
