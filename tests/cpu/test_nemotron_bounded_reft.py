"""Offline CPU test suite for BRICKS anti-catastrophic-forgetting adapters on Nemotron-H."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from torch.utils.checkpoint import checkpoint

from scripts.ft_nemotron_bounded_reft import (
    bounded_reft_nemotron as brick_nemotron,
)
from scripts.ft_nemotron_bounded_reft import (
    eval_nemotron_bounded_reft as eval_nemotron_brick,
)
from scripts.ft_nemotron_bounded_reft import (
    judge_eval_bounded_reft as judge_eval_brick,
)
from scripts.ft_nemotron_bounded_reft import (
    wc_audit_disagreements,
)
from scripts.ft_nemotron_bounded_reft.probe_decode_only_lora import DecodeOnlyLoRAGate, verify_decode_only_lora
from scripts.ft_nemotron_bounded_reft.train_nemotron_bounded_reft import (
    build_tiny_nemotron_model,
    build_tiny_sql_rows,
    compute_example_losses,
    encode_training_rows,
    probe_norms,
)
from scripts.ft_nemotron_sql_v3 import eval_v3_realdb

REPO_ROOT = Path(__file__).resolve().parents[2]


class _CachelessHybridBlock(nn.Module):
    """Minimal mock block accepting only `hidden_states` (no `cache` / `past_key_values` kwargs)."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states + 0.1 * torch.tanh(self.proj(hidden_states))


class _CachelessBackboneModel(nn.Module):
    """Mock model using `backbone.layers` (tests resolver + cache-less decode tracking)."""

    def __init__(self, vocab_size: int = 64, hidden_size: int = 32, num_layers: int = 4) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.backbone = nn.Module()
        self.backbone.layers = nn.ModuleList([_CachelessHybridBlock(hidden_size) for _ in range(num_layers)])
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(input_ids)
        for layer in self.backbone.layers:
            h = layer(h)
        return self.lm_head(h)


class _CacheKwargBlock(nn.Module):
    """Mock block mirroring transformers 5.24.1 `NemotronHBlock.forward(..., cache=...)` without `get_seq_length`."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache: object | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        del cache, use_cache
        return hidden_states + 0.1 * torch.tanh(self.proj(hidden_states))


class _OpaqueHybridCache:
    """Cache stub deliberately lacking `get_seq_length` (like Nemotron-H Mamba/MoE layers)."""

    def __init__(self) -> None:
        self.steps = 0


class _CacheKwargModel(nn.Module):
    def __init__(self, vocab_size: int = 64, hidden_size: int = 32, num_layers: int = 3) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_CacheKwargBlock(hidden_size) for _ in range(num_layers)])
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        cache: _OpaqueHybridCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, _OpaqueHybridCache | None]:
        if use_cache and cache is None:
            cache = _OpaqueHybridCache()
        h = self.embed(input_ids)
        for layer in self.model.layers:
            h = layer(h, cache=cache, use_cache=use_cache)
        if cache is not None:
            cache.steps += 1
        return self.lm_head(h), cache


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("scale_mode", ["unit", "rms_bounded", "l2_bounded", "l2_learned"])
def test_brick_operator_zero_B_exact_identity_and_bounds(dtype: torch.dtype, scale_mode: str) -> None:
    torch.manual_seed(0)
    hidden = torch.randn(2, 7, 48).to(dtype) * 25.0
    adapter = brick_nemotron.Brick(48, 8, scale_mode=scale_mode, scale_alpha=0.15)
    assert {p.dtype for p in adapter.parameters()} == {torch.float32}
    out0 = adapter(hidden)
    assert out0.dtype == dtype
    assert torch.equal(out0, hidden)
    assert float((out0.float() - hidden.float()).abs().max().item()) == 0.0

    with torch.no_grad():
        adapter.B.normal_(std=2.0)
    out1 = adapter(hidden)
    diff = (out1.float() - hidden.float()).norm(dim=-1)
    if scale_mode == "unit":
        # ||jn(x + delta) - jn(x)|| <= 2 (plus tiny bf16 rounding slack when dtype is bf16)
        tol = 0.05 if dtype == torch.bfloat16 else 1e-4
        assert float(diff.max().item()) <= 2.0 + tol
    elif scale_mode in ("l2_bounded", "l2_learned"):
        l2 = torch.linalg.vector_norm(hidden.float(), dim=-1).clamp_min(1e-6)
        bound = 2.0 * 0.15 * l2
        tol = 0.5 if dtype == torch.bfloat16 else 1e-3
        assert bool((diff <= bound + tol).all())
    else:
        rms = torch.sqrt((hidden.float() * hidden.float()).mean(dim=-1) + 1e-6)
        bound = 2.0 * 0.15 * rms
        tol = 0.05 if dtype == torch.bfloat16 else 1e-4
        assert bool((diff <= bound + tol).all())


@pytest.mark.parametrize("scale_mode", ["unit", "rms_bounded", "l2_bounded", "l2_learned"])
def test_step0_exact_bit_identity_logits_and_greedy_generate(scale_mode: str) -> None:
    model, tok = build_tiny_nemotron_model(num_layers=6, hidden_size=48, seed=11)
    model.eval()
    layers = (1, 2, 3, 4, 5)
    ids = torch.tensor([[2, 10, 11, 12, 13, 14]], dtype=torch.long)
    mask = torch.tensor([[False, False, False, True, True, True]], dtype=torch.bool)

    with torch.no_grad():
        base_logits = model(input_ids=ids, use_cache=False).logits
        base_gen = model.generate(
            input_ids=ids,
            max_new_tokens=6,
            do_sample=False,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )

        brick_nemotron.attach(model, layers=layers, rank=8, scale_mode=scale_mode)

        brick_nemotron.set_completion_mask(model, mask)
        masked_logits = model(input_ids=ids, use_cache=False).logits
        assert float((masked_logits - base_logits).abs().max().item()) == 0.0
        assert torch.equal(masked_logits, base_logits)

        brick_nemotron.set_decode_only(model)
        brick_gen = model.generate(
            input_ids=ids,
            max_new_tokens=6,
            do_sample=False,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        assert torch.equal(brick_gen, base_gen)


def test_prefill_invariance_completion_mask_and_decode_only_and_disabled() -> None:
    model, _ = build_tiny_nemotron_model(num_layers=6, hidden_size=48, seed=19)
    model.eval()
    layers = (1, 2, 3, 4, 5)
    ids = torch.tensor([[2, 15, 16, 17, 18, 19, 20]], dtype=torch.long)
    next_id = torch.tensor([[21]], dtype=torch.long)
    prompt_len = 4

    with torch.no_grad():
        base_full = model(input_ids=ids, use_cache=False).logits
        base_prefill = model(input_ids=ids, use_cache=True)
        base_prefill_logits = base_prefill.logits.clone()
        base_decode_logits = model(
            input_ids=next_id,
            past_key_values=base_prefill.past_key_values,
            use_cache=True,
        ).logits

        brick_nemotron.attach(model, layers=layers, rank=8)
        for idx in layers:
            model._brick_mount.bricks[str(idx)].B.normal_(std=0.5)

        # 1. `completion_mask`: prompt positions 0..prompt_len-1 (including last prompt token) stay untouched
        #    (up to float32 batched-GEMM 1-ULP rounding in MoE/Mamba layers; exact 0.0 at the Brick hook itself).
        comp_mask = torch.arange(ids.shape[1]).unsqueeze(0) >= prompt_len
        brick_nemotron.set_completion_mask(model, comp_mask)
        masked_full = model(input_ids=ids, use_cache=False).logits
        torch.testing.assert_close(masked_full[:, :prompt_len], base_full[:, :prompt_len], atol=1e-6, rtol=1e-6)
        assert not torch.allclose(masked_full[:, prompt_len:], base_full[:, prompt_len:])

        # 2. `decode_only`: prefill untouched (`0.0` diff), cached decode step adapts.
        brick_nemotron.set_decode_only(model)
        brick_prefill = model(input_ids=ids, use_cache=True)
        assert float((brick_prefill.logits - base_prefill_logits).abs().max().item()) == 0.0
        assert torch.equal(brick_prefill.logits, base_prefill_logits)

        brick_decode = model(
            input_ids=next_id,
            past_key_values=brick_prefill.past_key_values,
            use_cache=True,
        ).logits
        assert not torch.allclose(brick_decode, base_decode_logits)

        # 3. `set_disabled` and `detach` restore exact bit-identity.
        brick_nemotron.set_disabled(model)
        assert torch.equal(model(input_ids=ids, use_cache=False).logits, base_full)
        brick_nemotron.detach(model)
        assert not hasattr(model, "_brick_mount")
        assert torch.equal(model(input_ids=ids, use_cache=False).logits, base_full)


def test_consecutive_and_batched_generate_and_one_token_prefill_decode_only() -> None:
    model, tok = build_tiny_nemotron_model(num_layers=6, hidden_size=48, seed=23)
    model.eval()
    layers = (1, 2, 3, 4, 5)
    # Left-padded batch of 2 for consecutive multi-batch generate() calls.
    batch_ids = torch.tensor([[tok.pad_token_id, tok.pad_token_id, 2, 10, 11], [2, 12, 13, 14, 15]], dtype=torch.long)
    batch_attn = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.long)
    single_tok = torch.tensor([[12]], dtype=torch.long)
    next_tok = torch.tensor([[13]], dtype=torch.long)

    with torch.no_grad():
        bare_gen_1 = model.generate(
            input_ids=batch_ids,
            attention_mask=batch_attn,
            max_new_tokens=5,
            do_sample=False,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        bare_1tok_pre = model(input_ids=single_tok, use_cache=True)
        bare_1tok_pre_logits = bare_1tok_pre.logits.clone()
        bare_1tok_dec_logits = model(
            input_ids=next_tok,
            past_key_values=bare_1tok_pre.past_key_values,
            use_cache=True,
        ).logits

        brick_nemotron.attach(model, layers=layers, rank=8)
        for idx in layers:
            model._brick_mount.bricks[str(idx)].B.normal_(std=1.5)
        brick_nemotron.set_decode_only(model)

        # Two consecutive batched generate() calls without manual reset:
        # both must preserve exact first generated token (prefill untouched) and produce identical deterministic outputs.
        in_len = batch_ids.shape[1]
        gen_a = model.generate(
            input_ids=batch_ids,
            attention_mask=batch_attn,
            max_new_tokens=5,
            do_sample=False,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        gen_b = model.generate(
            input_ids=batch_ids,
            attention_mask=batch_attn,
            max_new_tokens=5,
            do_sample=False,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        assert torch.equal(gen_a[:, in_len], bare_gen_1[:, in_len])
        assert torch.equal(gen_b[:, in_len], bare_gen_1[:, in_len])
        assert torch.equal(gen_a, gen_b)

        # Two consecutive 1-token prefill+decode calls with GC in between (guards against Python id() reuse!).
        for _ in range(2):
            gc.collect()
            pre = model(input_ids=single_tok, use_cache=True)
            assert torch.equal(pre.logits, bare_1tok_pre_logits)
            dec = model(input_ids=next_tok, past_key_values=pre.past_key_values, use_cache=True)
            assert not torch.allclose(dec.logits, bare_1tok_dec_logits)
            del pre, dec


def test_decode_only_on_cacheless_and_opaque_cache_hybrid_mocks() -> None:
    torch.manual_seed(31)
    # 1. Cache-less mock block using `backbone.layers`
    cacheless = _CachelessBackboneModel(vocab_size=64, hidden_size=32, num_layers=4).eval()
    prompt = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    tok1 = torch.tensor([[5]], dtype=torch.long)
    tok2 = torch.tensor([[6]], dtype=torch.long)

    with torch.no_grad():
        base_pre = cacheless(prompt)
        base_dec1 = cacheless(tok1)
        base_dec2 = cacheless(tok2)

        brick_nemotron.attach(cacheless, layers=(0, 2, 3), rank=4)
        for idx in (0, 2, 3):
            cacheless._brick_mount.bricks[str(idx)].B.normal_(std=0.8)
        brick_nemotron.set_decode_only(cacheless, allow_cacheless=True)

        # Two consecutive cycles: prefill (len=4) -> decode (len=1) -> decode (len=1)
        for _ in range(2):
            assert torch.equal(cacheless(prompt), base_pre)
            assert not torch.allclose(cacheless(tok1), base_dec1)
            assert not torch.allclose(cacheless(tok2), base_dec2)

    # 2. Opaque cache kwarg mock (transformers 5.24.1 `cache=` signature, no `get_seq_length`)
    opaque = _CacheKwargModel(vocab_size=64, hidden_size=32, num_layers=3).eval()
    one_tok = torch.tensor([[7]], dtype=torch.long)
    with torch.no_grad():
        base_1, base_c = opaque(one_tok, use_cache=True)
        base_2, _ = opaque(tok1, cache=base_c, use_cache=True)
        del base_c

        brick_nemotron.attach(opaque, layers=(1, 2), rank=4)
        for idx in (1, 2):
            opaque._brick_mount.bricks[str(idx)].B.normal_(std=0.8)
        brick_nemotron.set_decode_only(opaque)

        for _ in range(2):
            gc.collect()
            pre_logits, c = opaque(one_tok, use_cache=True)
            assert torch.equal(pre_logits, base_1)
            dec_logits, _ = opaque(tok1, cache=c, use_cache=True)
            assert not torch.allclose(dec_logits, base_2)
            del c


def test_gradient_flow_all_five_layers_and_zero_base_grads_with_checkpointing() -> None:
    model, _ = build_tiny_nemotron_model(num_layers=6, hidden_size=48, seed=29)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    layers = (1, 2, 3, 4, 5)
    params = brick_nemotron.attach(model, layers=layers, rank=8)
    assert len(params) == 10  # 5 layers x (A, B)

    ids = torch.tensor([[2, 10, 11, 12, 13, 14, 15, 16]], dtype=torch.long)
    comp_mask = torch.tensor([[False, False, False, False, True, True, True, True]], dtype=torch.bool)
    brick_nemotron.set_completion_mask(model, comp_mask)

    # Step 1 (B == 0): every B has non-zero grad, every A has defined grad tensor, zero grads on base.
    loss1 = model(input_ids=ids, use_cache=False).logits[:, 4:].square().mean()
    loss1.backward()
    brick_param_ids = {id(p) for p in params}
    assert {id(p) for p in model.parameters() if p.requires_grad} == brick_param_ids
    assert {id(p) for p in model.parameters() if p.grad is not None} == brick_param_ids
    for idx in layers:
        b_mod = model._brick_mount.bricks[str(idx)]
        assert b_mod.A.grad is not None and torch.isfinite(b_mod.A.grad).all()
        assert b_mod.B.grad is not None and torch.isfinite(b_mod.B.grad).all()
        assert int(torch.count_nonzero(b_mod.B.grad).item()) > 0

    # Step 2 (after updating B): BOTH A and B across ALL 5 layers receive finite non-zero gradients!
    opt = torch.optim.AdamW(params, lr=1e-2)
    opt.step()
    opt.zero_grad(set_to_none=True)

    loss2 = model(input_ids=ids, use_cache=False).logits[:, 4:].square().mean()
    loss2.backward()
    assert {id(p) for p in model.parameters() if p.grad is not None} == brick_param_ids
    for idx in layers:
        b_mod = model._brick_mount.bricks[str(idx)]
        assert b_mod.A.grad is not None and int(torch.count_nonzero(b_mod.A.grad).item()) > 0
        assert b_mod.B.grad is not None and int(torch.count_nonzero(b_mod.B.grad).item()) > 0


@pytest.mark.parametrize("scale_mode", ["unit", "rms_bounded", "l2_bounded", "l2_learned"])
def test_kl_anchor_and_buggy_margin_step0_zero_then_positive(scale_mode: str) -> None:
    model, tok = build_tiny_nemotron_model(num_layers=2, hidden_size=48, seed=37)
    rows = build_tiny_sql_rows()[:2]
    examples, stats = encode_training_rows(tok, rows, max_seq_len=512, include_buggy=True)
    assert stats["kept"] == 2
    assert stats["with_buggy"] == 2

    params = brick_nemotron.attach(model, layers=(0, 1), rank=8, scale_mode=scale_mode, scale_alpha=0.15)
    probe = probe_norms(model, (0, 1), examples)
    assert probe["layers"]["0"]["mean_h_norm"] > 0.0
    assert probe["layers"]["1"]["mean_completion_h_norm"] > 0.0

    model.train()
    opt = torch.optim.AdamW(params, lr=5e-3)

    # Step 0 (B == 0): KL must be EXACTLY 0.0 and max_abs_diff == 0.0.
    opt.zero_grad(set_to_none=True)
    res0 = compute_example_losses(
        model,
        examples[0],
        kl_beta=0.1,
        buggy_margin_weight=0.2,
        measure_max_diff=True,
    )
    assert res0["max_abs_diff"] == 0.0
    assert float(res0["kl_sum"].item()) == 0.0
    assert res0["margin_loss"] is not None and torch.isfinite(res0["margin_loss"])

    loss0 = (res0["ce_sum"] + 0.1 * res0["kl_sum"]) / res0["target_count"] + 0.2 * res0["margin_loss"]
    loss0.backward()
    opt.step()

    # After 1 step (B != 0): live base-model KL anchor must be strictly > 0.0.
    res1 = compute_example_losses(model, examples[0], kl_beta=0.1, measure_max_diff=True)
    assert res1["max_abs_diff"] > 0.0
    assert float(res1["kl_sum"].item()) > 0.0


def test_safetensors_roundtrip_sha256_and_reject_non_fp32(tmp_path: Path) -> None:
    model_a, _ = build_tiny_nemotron_model(num_layers=6, hidden_size=48, seed=41)
    layers = (1, 2, 3, 4, 5)
    brick_nemotron.attach(model_a, layers=layers, rank=6, scale_mode="rms_bounded", scale_alpha=0.2)
    with torch.no_grad():
        for idx in layers:
            model_a._brick_mount.bricks[str(idx)].B.normal_(std=0.25)

    ckpt = tmp_path / "brick.safetensors"
    saved_path, sha = brick_nemotron.save_brick(model_a, ckpt, metadata={"tag": "roundtrip"})
    assert saved_path == ckpt
    assert Path(f"{ckpt}.sha256").is_file()
    assert brick_nemotron.file_sha256(ckpt) == sha

    # Roundtrip load onto a fresh identical model
    model_b, _ = build_tiny_nemotron_model(num_layers=6, hidden_size=48, seed=41)
    info = brick_nemotron.load_brick(model_b, ckpt)
    assert info["sha256"] == sha
    assert info["layers"] == list(layers)
    assert info["rank"] == 6
    assert info["scale_mode"] == "rms_bounded"
    assert info["scale_alpha"] == pytest.approx(0.2)
    assert all(not p.requires_grad for p in model_b._brick_mount.parameters())

    ids = torch.tensor([[2, 8, 9, 10, 11]], dtype=torch.long)
    mask = torch.tensor([[False, False, True, True, True]], dtype=torch.bool)
    with torch.no_grad():
        brick_nemotron.set_completion_mask(model_a, mask)
        brick_nemotron.set_completion_mask(model_b, mask)
        assert torch.equal(
            model_a(input_ids=ids, use_cache=False).logits, model_b(input_ids=ids, use_cache=False).logits
        )

    # Corrupted SHA-256 sidecar must fail closed
    sha_file = Path(f"{ckpt}.sha256")
    sha_file.write_text("0" * 64 + "  brick.safetensors\n", encoding="ascii")
    model_c, _ = build_tiny_nemotron_model(num_layers=6, hidden_size=48, seed=41)
    with pytest.raises(ValueError, match="SHA-256 sidecar mismatch"):
        brick_nemotron.load_brick(model_c, ckpt)

    # Non-fp32 safetensors checkpoint must be rejected strictly
    bad_ckpt = tmp_path / "bad_bf16.safetensors"
    bf16_weights = {k: v.to(dtype=torch.bfloat16) for k, v in brick_nemotron.state_dict(model_a).items()}
    save_file(
        bf16_weights,
        str(bad_ckpt),
        metadata={
            "format": brick_nemotron.CHECKPOINT_FORMAT,
            "layers": json.dumps(list(layers)),
            "rank": "6",
            "hidden_size": "48",
            "scale_mode": "rms_bounded",
            "scale_alpha": "0.2",
        },
    )
    model_d, _ = build_tiny_nemotron_model(num_layers=6, hidden_size=48, seed=41)
    with pytest.raises(ValueError, match="must be float32"):
        brick_nemotron.load_brick(model_d, bad_ckpt, verify_sha256=False)


def _run_module(module: str, args: list[str], log_path: Path) -> str:
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONPATH": str(REPO_ROOT)}
    proc = subprocess.run(
        [sys.executable, "-B", "-m", module, *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    combined = proc.stdout + "\n" + proc.stderr
    log_path.write_text(combined, encoding="utf-8")
    assert proc.returncode == 0, combined[-3000:]
    return combined


def test_svd_compress_brick_matches_dense_rank_k_and_roundtrips(tmp_path: Path) -> None:
    hidden_size, layer, source_rank, target_rank = 8, 1, 3, 2
    model = _CachelessBackboneModel(hidden_size=hidden_size)
    brick_nemotron.attach(model, layers=(layer,), rank=source_rank, scale_mode="l2_learned", scale_alpha=0.06)
    source = brick_nemotron.get_mount(model).bricks[str(layer)]
    rng = torch.Generator().manual_seed(307)
    with torch.no_grad():
        source.A.copy_(torch.randn(source.A.shape, generator=rng))
        source.B.copy_(torch.randn(source.B.shape, generator=rng))
        source.log_alpha.fill_(0.75)
        dense = source.B.double() @ source.A.double()
    u, s, vh = torch.linalg.svd(dense, full_matrices=False)
    expected = (u[:, :target_rank] * s[:target_rank]) @ vh[:target_rank]
    assert s[target_rank] > 0.1
    checkpoint, _ = brick_nemotron.save_brick(model, tmp_path / "brick.safetensors")
    compressed = tmp_path / "compressed" / "brick.safetensors"
    _run_module(
        "scripts.ft_nemotron_bounded_reft.svd_compress_bounded_reft",
        ["--in-brick", str(checkpoint), "--rank", str(target_rank), "--out-brick", str(compressed), "--verify-sha256"],
        tmp_path / "svd.log",
    )

    fresh = _CachelessBackboneModel(hidden_size=hidden_size)
    info = brick_nemotron.load_brick(fresh, compressed)
    reduced = brick_nemotron.get_mount(fresh).bricks[str(layer)]
    assert info["rank"] == target_rank
    assert info["scale_mode"] == "l2_learned"
    assert info["scale_alpha"] == 0.06
    assert reduced.A.shape == (target_rank, hidden_size)
    assert reduced.B.shape == (hidden_size, target_rank)
    assert torch.equal(reduced.log_alpha, source.log_alpha)
    torch.testing.assert_close(reduced.B.double() @ reduced.A.double(), expected, atol=1e-6, rtol=1e-6)
    summary = json.loads(Path(f"{compressed}.json").read_text(encoding="utf-8"))
    assert summary["sha256"] == info["sha256"]
    assert summary["retained_energy_fraction"][str(layer)] == pytest.approx(
        (expected.square().sum() / dense.square().sum()).item()
    )


def test_end_to_end_tiny_train_and_eval_smoke(tmp_path: Path) -> None:
    train_dir = tmp_path / "tiny_train"
    train_out = _run_module(
        "scripts.ft_nemotron_bounded_reft.train_nemotron_bounded_reft",
        [
            "--tiny",
            "--steps",
            "5",
            "--batch-size",
            "4",
            "--lr",
            "3e-3",
            "--kl-beta",
            "0.05",
            "--save-every",
            "2",
            "--out",
            str(train_dir),
        ],
        tmp_path / "train.log",
    )

    run = json.loads((train_dir / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "complete"
    assert run["step0_max_abs_diff"] == 0.0
    assert run["gradient_checkpointing"] == "non-reentrant"
    assert len(run["loss_history"]) == 5
    assert run["loss_history"][0]["kl_loss"] == 0.0
    assert run["loss_history"][-1]["kl_loss"] > 0.0
    assert run["loss_history"][-1]["ce_loss"] < run["loss_history"][0]["ce_loss"]
    assert run["loss_history"][-1]["mean_loss"] < run["loss_history"][0]["mean_loss"]
    assert run["h_norm_probe"]["layers"]["0"]["mean_h_norm"] > 0.0
    assert run["h_norm_probe"]["layers"]["1"]["mean_completion_h_norm"] > 0.0
    assert [c["step"] for c in run["periodic_checkpoints"]] == [2, 4]

    ckpt = train_dir / "brick.safetensors"
    assert ckpt.is_file()
    assert brick_nemotron.file_sha256(ckpt) == run["checkpoint_sha256"]

    events = [json.loads(ln) for ln in train_out.splitlines() if ln.startswith('{"event"')]
    assert events[0]["event"] == "pre_step_0_h_norms"

    # End-to-end `--tiny` eval smoke against the trained brick
    eval_receipt = tmp_path / "tiny_eval" / "receipt.json"
    eval_rollouts = tmp_path / "tiny_eval" / "rollouts.jsonl"
    _run_module(
        "scripts.ft_nemotron_bounded_reft.eval_nemotron_bounded_reft",
        [
            "--tiny",
            "--brick",
            str(ckpt),
            "--limit",
            "4",
            "--max-new-tokens",
            "16",
            "--out-receipt",
            str(eval_receipt),
            "--out-rollouts",
            str(eval_rollouts),
        ],
        tmp_path / "eval.log",
    )

    rec = json.loads(eval_receipt.read_text(encoding="utf-8"))
    assert rec["brick"]["sha256"] == run["checkpoint_sha256"]
    assert rec["brick_sanity"]["off_bit_identical"] is True
    assert rec["brick_sanity"]["off_max_abs_diff"] == 0.0
    assert rec["brick_sanity"]["prefill_untouched"] is True
    assert rec["brick_sanity"]["prefill_max_abs_diff"] == 0.0
    assert rec["brick_sanity"]["decode_max_abs_diff"] > 0.0
    assert rec["first_token_differences"] == 0
    assert rec["num_items"] == 4
    assert len(eval_rollouts.read_text(encoding="utf-8").splitlines()) == 8  # 4 bare + 4 brick


def test_realdb_mode_receipt_compares_cleanly_via_eval_v3_realdb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "mini.sqlite"
    con = sqlite3.connect(str(db_path))
    try:
        con.executescript("CREATE TABLE items (id INT, active INT); INSERT INTO items VALUES (1, 1), (2, 0), (3, 1);")
        con.commit()
    finally:
        con.close()

    tasks_path = tmp_path / "realdb_tasks.jsonl"
    task = {
        "task_id": "realdb_smoke_00",
        "db_id": "mini",
        "db_path": str(db_path),
        "source": "tiny_realdb",
        "prompt_format": "minimal_direct",
        "bug_families": ["comparison_logic"],
        "has_injection": False,
        "order_sensitive": True,
        "gold_sql": "SELECT id FROM items WHERE active = 1 ORDER BY id;",
        "buggy_sql": "SELECT id FROM items WHERE active = 0 ORDER BY id;",
        "prompt_bare": "Fix SQL: SELECT id FROM items WHERE active = 0 ORDER BY id;",
    }
    tasks_path.write_text(json.dumps(task) + "\n", encoding="utf-8")

    # Save a non-zero brick matching the 2-layer tiny model
    model_save, _ = build_tiny_nemotron_model(num_layers=2, hidden_size=48, seed=55)
    brick_nemotron.attach(model_save, layers=(0, 1), rank=4)
    with torch.no_grad():
        model_save._brick_mount.bricks["1"].B.normal_(std=0.2)
    ckpt_path = tmp_path / "brick.safetensors"
    brick_nemotron.save_brick(model_save, ckpt_path)

    def _fake_loader(_source, _revision, *_a, **_kw):
        m, t = build_tiny_nemotron_model(num_layers=2, hidden_size=48, seed=55)
        m.eval()
        return m, t, "tiny-nemotron-h-2L", False

    monkeypatch.setattr(eval_v3_realdb, "load_model_and_tokenizer", _fake_loader)

    bare_receipt = tmp_path / "bare.json"
    eval_v3_realdb.evaluate_realdb_split(
        tasks_path=tasks_path,
        source=eval_nemotron_brick.ModelSource(base_model="tiny-nemotron-h-2L", adapter=None),
        revision="local",
        arm="bare",
        seeds=[101],
        max_new_tokens=8,
        temperature=0.0,
        top_p=1.0,
        batch_size=1,
        enable_thinking=False,
        out_receipt=bare_receipt,
    )

    brick_receipt = tmp_path / "brick.json"
    args = eval_nemotron_brick.build_arg_parser().parse_args(
        [
            "--brick",
            str(ckpt_path),
            "--mode",
            "realdb",
            "--tasks",
            str(tasks_path),
            "--arm",
            "trained",
            "--seeds",
            "101",
            "--max-new-tokens",
            "8",
            "--temperature",
            "0.0",
            "--top-p",
            "1.0",
            "--batch-size",
            "1",
            "--out-receipt",
            str(brick_receipt),
        ]
    )
    out_rec = eval_nemotron_brick.evaluate_realdb_brick(args)
    assert out_rec["brick_sanity"]["off_bit_identical"] is True
    assert out_rec["brick_sanity"]["prefill_untouched"] is True
    assert out_rec["brick_sanity"]["decode_max_abs_diff"] > 0.0
    assert out_rec["is_brick_adapter"] is True

    cmp_out = eval_v3_realdb.compare_receipts_files(bare_receipt, brick_receipt)
    assert cmp_out["n_items"] == 1
    assert cmp_out["baseline_arm"] == "bare"
    assert cmp_out["candidate_arm"] == "trained"


class _FakePeftLinear(nn.Module):
    """Lightweight PEFT BaseTunerLayer mock (zero CUDA dependency) for CPU testing DecodeOnlyLoRAGate."""

    adapter_layer_names = ("lora_A", "lora_B")

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.base = nn.Linear(hidden_size, hidden_size, bias=False)
        self.lora_B = nn.ModuleDict({"default": nn.Linear(hidden_size, hidden_size, bias=False)})
        self._disable_adapters = False

    def enable_adapters(self, enabled: bool) -> None:
        self._disable_adapters = not enabled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self._disable_adapters:
            out = out + self.lora_B["default"](x)
        return out


class _FakePeftBlock(nn.Module):
    def __init__(self, hidden_size: int, kind: str) -> None:
        super().__init__()
        if kind == "attn":
            self.q_proj = _FakePeftLinear(hidden_size)
            self.o_proj = _FakePeftLinear(hidden_size)
        else:
            self.in_proj = _FakePeftLinear(hidden_size)
            self.out_proj = _FakePeftLinear(hidden_size)
        self.kind = kind

    def forward(
        self, hidden_states: torch.Tensor, cache: object | None = None, use_cache: bool = False
    ) -> torch.Tensor:
        del cache, use_cache
        if self.kind == "attn":
            return hidden_states + 0.1 * self.o_proj(torch.tanh(self.q_proj(hidden_states)))
        return hidden_states + 0.1 * self.out_proj(torch.tanh(self.in_proj(hidden_states)))


class _FakePeftCausalModel(nn.Module):
    def __init__(self, vocab_size: int = 32, hidden_size: int = 16) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_FakePeftBlock(hidden_size, "mamba"), _FakePeftBlock(hidden_size, "attn")])
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, *, cache: _OpaqueHybridCache | None = None, use_cache: bool = False):
        if use_cache and cache is None:
            cache = _OpaqueHybridCache()
        h = self.embed(input_ids)
        for layer in self.model.layers:
            h = layer(h, cache=cache, use_cache=use_cache)
        logits = self.lm_head(h)
        return type("_Out", (), {"logits": logits, "cache": cache})()


def test_decode_only_lora_gate_prefill_invariance_and_filters() -> None:
    torch.manual_seed(77)
    model = _FakePeftCausalModel().eval()

    class _DummyTok:
        def encode(self, _text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [1, 2, 3, 4, 5, 6]

    # 1. Decode-only all adapters: prefill bit-identical (0.0 diff), decode adapts
    gate_all = DecodeOnlyLoRAGate(model, module_filter="all", min_layer=0, decode_only=True)
    counts = gate_all.attach()
    assert counts == {"active_tuner_layers": 4, "disabled_tuner_layers": 0, "total_tuner_layers": 4}
    sanity = verify_decode_only_lora(model, _DummyTok(), gate_all)
    assert sanity["prefill_untouched"] is True
    assert sanity["prefill_max_abs_diff"] == 0.0
    assert sanity["decode_max_abs_diff"] > 0.0
    gate_all.detach()

    # 2. Attn-only filter disables Mamba in_proj/out_proj permanently
    gate_attn = DecodeOnlyLoRAGate(model, module_filter="attn_only", min_layer=1, decode_only=True)
    counts_attn = gate_attn.attach()
    assert counts_attn == {"active_tuner_layers": 2, "disabled_tuner_layers": 2, "total_tuner_layers": 4}
    sanity_attn = verify_decode_only_lora(model, _DummyTok(), gate_attn)
    assert sanity_attn["prefill_untouched"] is True
    assert sanity_attn["decode_max_abs_diff"] > 0.0
    gate_attn.detach()


def test_stacked_decode_only_lora_plus_bricks_zero_prompt_drift_and_completion_mask() -> None:
    torch.manual_seed(91)
    model = _FakePeftCausalModel(vocab_size=32, hidden_size=16).eval()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
    next_id = torch.tensor([[7]], dtype=torch.long)

    # Pure untouched base logits (all LoRA disabled)
    for mod in model.modules():
        if hasattr(mod, "enable_adapters"):
            mod.enable_adapters(False)
    with torch.no_grad():
        base_full = model(input_ids=ids, use_cache=False).logits.clone()
        base_pre = model(input_ids=ids, use_cache=True)
        base_pre_logits = base_pre.logits.clone()
        base_dec_logits = model(input_ids=next_id, cache=base_pre.cache, use_cache=True).logits.clone()

    # Attach l2_learned BRICKS on top of frozen LoRA -> synchronized mount
    params = brick_nemotron.attach(model, layers=(0, 1), rank=4, scale_mode="l2_learned", scale_alpha=0.18)
    assert len(params) == 6  # 2 layers x (A, B, log_alpha)
    with torch.no_grad():
        model._brick_mount.bricks["1"].B.normal_(std=0.3)

    # 1. set_disabled -> exact 0.0 diff vs untouched base
    with torch.no_grad():
        brick_nemotron.set_disabled(model)
        assert torch.equal(model(input_ids=ids, use_cache=False).logits, base_full)

        # 2. set_completion_mask -> prompt positions 0..2 bit-identical (0.0 diff!), completion 3..5 adapted
        mask = torch.tensor([[False, False, False, True, True, True]], dtype=torch.bool)
        brick_nemotron.set_completion_mask(model, mask)
        masked_full = model(input_ids=ids, use_cache=False).logits
        torch.testing.assert_close(masked_full[:, :3], base_full[:, :3], atol=1e-6, rtol=1e-6)
        assert not torch.allclose(masked_full[:, 3:], base_full[:, 3:])

        # 3. set_decode_only -> prefill bit-identical (0.0 diff!), cached decode adapts
        brick_nemotron.set_decode_only(model)
        pre = model(input_ids=ids, use_cache=True)
        assert torch.equal(pre.logits, base_pre_logits)
        dec = model(input_ids=next_id, cache=pre.cache, use_cache=True)
        assert not torch.allclose(dec.logits, base_dec_logits)


def test_stacked_lora_plus_bricks_non_reentrant_checkpoint_dual_forward_backward() -> None:
    """Regression test: gold + buggy dual forwards with different lengths under non-reentrant checkpointing."""
    torch.manual_seed(97)
    model = _FakePeftCausalModel(vocab_size=32, hidden_size=16)
    model.requires_grad_(False)
    for mod in model.modules():
        if isinstance(mod, _FakePeftLinear):
            mod.lora_dropout = nn.ModuleDict({"default": nn.Dropout(p=0.5)})

    params = brick_nemotron.attach(model, layers=(0, 1), rank=4, scale_mode="l2_learned", scale_alpha=0.20)
    with torch.no_grad():
        for b in model._brick_mount.bricks.values():
            b.B.normal_(std=0.1)
    model.train()

    def _run(ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
        mask = torch.arange(ids.shape[1]).unsqueeze(0) >= prompt_len
        brick_nemotron.set_completion_mask(model, mask)
        h = model.embed(ids)
        for idx, layer in enumerate(model.model.layers):
            # Brick pre-hook runs outside checkpoint (matching HF), inner LoRA `lora_B` hook runs inside!
            adapted = model._brick_mount.bricks[str(idx)](h)
            h = torch.where(mask.unsqueeze(-1), adapted, h)
            h = checkpoint(lambda x, ly=layer: ly.forward(x, use_cache=False), h, use_reentrant=False)
        return model.lm_head(h)

    gold_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7]], dtype=torch.long)  # prompt_len=3, len=7
    buggy_ids = torch.tensor([[1, 2, 3, 8, 9]], dtype=torch.long)  # prompt_len=3, len=5 (different length!)

    logits_g = _run(gold_ids, 3)
    logits_b = _run(buggy_ids, 3)

    loss = logits_g[:, 3:].pow(2).mean() + logits_b[:, 3:].pow(2).mean()
    loss.backward()
    assert all(p.grad is not None for p in params)
    assert all(torch.isfinite(p.grad).all() for p in params)


def test_judge_eval_brick_resolve_model_target_and_atomic_publish(tmp_path: Path) -> None:
    # 1. Default base model resolves to bare.
    arm, brick = judge_eval_brick.resolve_model_target(judge_eval_brick.DEFAULT_MODEL)
    assert arm == "bare" and brick is None

    # 2. Local brick.safetensors file and directory containing brick.safetensors resolve to trained.
    ckpt_dir = tmp_path / "run_dir"
    ckpt_dir.mkdir()
    brick_file = ckpt_dir / "brick.safetensors"
    brick_file.write_bytes(b"fake-safetensors")
    assert judge_eval_brick.resolve_model_target(str(brick_file)) == ("trained", brick_file)
    assert judge_eval_brick.resolve_model_target(str(ckpt_dir)) == ("trained", brick_file)

    # 3. Empty dir fails closed; local dir with bare config.json resolves to bare; missing local path fails closed.
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="neither brick.safetensors nor"):
        judge_eval_brick.resolve_model_target(str(empty_dir))

    bare_dir = tmp_path / "bare_dir"
    bare_dir.mkdir()
    (bare_dir / "config.json").write_text('{"model_type": "nemotron_h"}\n', encoding="utf-8")
    assert judge_eval_brick.resolve_model_target(str(bare_dir)) == ("bare", None)

    with pytest.raises(FileNotFoundError, match="Local model path does not exist"):
        judge_eval_brick.resolve_model_target("./missing/brick.safetensors")

    # 4. HF repo ID preserves symlink snapshot path (no .resolve() detaching sibling .sha256!) and fetches .sha256.
    calls: list[tuple[str, str, str | None]] = []
    blobs_dir = tmp_path / "hf_blobs"
    snap_dir = tmp_path / "hf_snap"
    blobs_dir.mkdir()
    snap_dir.mkdir()
    blob_w = blobs_dir / "blob_weights"
    blob_w.write_bytes(b"fake-safetensors")
    snap_w = snap_dir / "brick.safetensors"
    snap_w.symlink_to(blob_w)
    snap_sha = snap_dir / "brick.safetensors.sha256"
    snap_sha.write_text("deadbeef  brick.safetensors\n", encoding="ascii")

    def _fake_download(*, repo_id: str, filename: str, revision: str | None = None) -> str:
        calls.append((repo_id, filename, revision))
        return str(snap_w if filename == "brick.safetensors" else snap_sha)

    arm_hf, brick_hf = judge_eval_brick.resolve_model_target(
        "example-org/nemotron-bricks",
        brick_revision="abc123",
        hf_download_fn=_fake_download,
    )
    assert arm_hf == "trained" and brick_hf == snap_w
    assert Path(f"{brick_hf}.sha256").is_file()
    assert calls == [
        ("example-org/nemotron-bricks", "brick.safetensors", "abc123"),
        ("example-org/nemotron-bricks", "brick.safetensors.sha256", "abc123"),
    ]

    # Fail closed if HF .sha256 download fails when verify_sha256=True.
    def _fake_download_no_sha(*, repo_id: str, filename: str, revision: str | None = None) -> str:
        if filename.endswith(".sha256"):
            raise FileNotFoundError("404 .sha256")
        return str(snap_w)

    with pytest.raises(FileNotFoundError, match="404"):
        judge_eval_brick.resolve_model_target(
            "example-org/nemotron-bricks",
            verify_sha256=True,
            hf_download_fn=_fake_download_no_sha,
        )

    # 5. publish_atomic never clobbers an existing receipt.
    out_dir = tmp_path / "out"
    for expected_name in ("demo.json", "demo-2.json"):
        s_rec = tmp_path / f"r_{expected_name}"
        s_rol = tmp_path / f"l_{expected_name}"
        s_rec.write_text('{"ok": true}\n', encoding="utf-8")
        s_rol.write_text('{"row": 1}\n', encoding="utf-8")
        final_rec, final_rol = judge_eval_brick.publish_atomic(s_rec, s_rol, out_dir, "demo")
        assert final_rec.name == expected_name
        assert final_rec.is_file() and final_rol.is_file()
        assert not s_rec.exists() and not s_rol.exists()


def test_bricks_p0_hydrogen_invariants_toggle_uncached_reused_cache_and_right_pad() -> None:
    """Covers Hydrogen P0 audit edge cases: uncached 1-tok, reused cache 1-tok prefill, ON/OFF toggle, right-pad batch."""
    torch.manual_seed(131)
    model, _ = build_tiny_nemotron_model(num_layers=4, hidden_size=32, seed=131)
    model.eval()
    prompt = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    one_tok = torch.tensor([[7]], dtype=torch.long)

    with torch.no_grad():
        base_prompt = model(input_ids=prompt, use_cache=False).logits.clone()
        base_1tok = model(input_ids=one_tok, use_cache=False).logits.clone()

        brick_nemotron.attach(model, layers=(1, 3), rank=4, scale_mode="l2_learned", scale_alpha=0.15)
        for b in model._brick_mount.bricks.values():
            b.B.normal_(std=0.5)

        # 1. Toggle sequence: decode_only -> disabled -> decode_only -> completion_mask -> disabled
        brick_nemotron.set_decode_only(model)
        _ = model(input_ids=prompt, use_cache=True)
        brick_nemotron.set_disabled(model)
        assert torch.equal(model(input_ids=prompt, use_cache=False).logits, base_prompt)
        brick_nemotron.set_decode_only(model)
        mask = torch.tensor([[False, False, True, True]], dtype=torch.bool)
        brick_nemotron.set_completion_mask(model, mask)
        brick_nemotron.set_disabled(model)
        assert torch.equal(model(input_ids=prompt, use_cache=False).logits, base_prompt)

        # 2. Uncached 1-tok call after prior prefill stays exact 0.0 diff even when layer-0 omits `use_cache`.
        brick_nemotron.set_decode_only(model)
        pre = model(input_ids=prompt, use_cache=True)
        assert torch.equal(pre.logits, base_prompt)
        uncached_1tok = model(input_ids=one_tok, use_cache=False).logits
        assert torch.equal(uncached_1tok, base_1tok)

        # 3. Reused cache with cache_position=[0] (1-tok prefill) stays exact 0.0 diff vs disabled on identical cache.
        cache_kw = "cache" if hasattr(pre, "cache") and pre.cache is not None else "past_key_values"
        reused_a = getattr(pre, cache_kw)
        pre_b = model(input_ids=prompt, use_cache=True)
        reused_b = getattr(pre_b, cache_kw)
        brick_nemotron.set_disabled(model)
        base_reused_pre = model(
            input_ids=one_tok,
            use_cache=True,
            cache_position=torch.tensor([0], dtype=torch.long),
            **{cache_kw: reused_a},
        ).logits.clone()
        brick_nemotron.set_decode_only(model)
        # Prime tracker with reused_b as active cache, then call with cache_position=[0] -> must treat as prefill (0.0 diff!).
        model._brick_mount._prefill_seen = True
        model._brick_mount._record_cache(reused_b)
        out_reused_pre = model(
            input_ids=one_tok,
            use_cache=True,
            cache_position=torch.tensor([0], dtype=torch.long),
            **{cache_kw: reused_b},
        ).logits
        assert model._brick_mount._step_is_decode is False
        assert torch.equal(out_reused_pre, base_reused_pre)

        # 4. Right-padded variable-length batch prefill stays exact 0.0 diff.
        batch_ids = torch.tensor([[1, 2, 3, 0], [4, 5, 6, 7]], dtype=torch.long)
        batch_attn = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.long)
        brick_nemotron.set_disabled(model)
        base_batch = model(input_ids=batch_ids, attention_mask=batch_attn, use_cache=True).logits.clone()
        brick_nemotron.set_decode_only(model)
        brick_batch = model(input_ids=batch_ids, attention_mask=batch_attn, use_cache=True).logits
        assert torch.equal(brick_batch, base_batch)


def test_load_brick_fails_closed_when_sha256_sidecar_missing(tmp_path: Path) -> None:
    model, _ = build_tiny_nemotron_model(num_layers=4, hidden_size=32, seed=139)
    brick_nemotron.attach(model, layers=(1, 3), rank=4, scale_mode="l2_learned", scale_alpha=0.06)
    ckpt, _ = brick_nemotron.save_brick(model, tmp_path / "brick.safetensors")
    Path(f"{ckpt}.sha256").unlink()
    brick_nemotron.detach(model)
    with pytest.raises(FileNotFoundError, match="SHA-256 sidecar missing"):
        brick_nemotron.load_brick(model, ckpt, verify_sha256=True)


def test_bricks_linear_unbounded_direft_control_and_2d_moe_lora_hook() -> None:
    torch.manual_seed(149)
    b = brick_nemotron.Brick(16, 4, scale_mode="linear_unbounded", scale_alpha=0.06)
    with torch.no_grad():
        b.B.normal_(std=0.2)
        x = torch.randn(1, 5, 16)
        expected = x + (x @ b.A.T) @ b.B.T
        torch.testing.assert_close(b(x), expected, atol=1e-6, rtol=1e-6)

    b_scaled = brick_nemotron.Brick(16, 4, scale_mode="linear_scaled", scale_alpha=0.06)
    assert b_scaled.effective_alpha() == 0.03
    with torch.no_grad():
        b_scaled.A.copy_(b.A)
        b_scaled.B.copy_(b.B)
        expected_scaled = x + 0.03 * ((x @ b_scaled.A.T) @ b_scaled.B.T)
        torch.testing.assert_close(b_scaled(x), expected_scaled, atol=1e-6, rtol=1e-6)

    # Verify 2D MoE `(B*S, D)` tensors are untouched by `mask_lora_b_output` (no feature corruption).
    model = _FakePeftCausalModel(vocab_size=32, hidden_size=16)
    brick_nemotron.attach(model, layers=(0, 1), rank=4)
    mount = brick_nemotron.get_mount(model)
    brick_nemotron.set_completion_mask(model, torch.tensor([[False, False, True, True]], dtype=torch.bool))
    moe_2d = torch.randn(4, 16)
    out_2d = mount.mask_lora_b_output(nn.Identity(), (), moe_2d)
    assert torch.equal(out_2d, moe_2d)
    # Verify detach restores pre-attach LoRA state cleanly.
    brick_nemotron.detach(model)
    assert all(not getattr(m, "disable_adapters", False) for m in model.modules() if hasattr(m, "disable_adapters"))


def test_wc_audit_disagreements_fails_closed_before_writing_final_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    guard_p = tmp_path / "guard.json"
    guard_p.write_text('{"deployment_id": "d1"}\n', encoding="utf-8")
    tasks_p = tmp_path / "dev.jsonl"
    tasks_p.write_text(json.dumps({"task_id": "t1", "prompt_bare": "Fix SQL", "gold_sql": "SELECT 1;"}) + "\n")
    roll_p = tmp_path / "r.jsonl"
    roll_p.write_text(json.dumps({"task_id": "t1", "seed": 101, "reply": "```sql\nSELECT 1;\n```"}) + "\n")

    def _fail_batch(items, **_kwargs):
        return {ck: {"flagged": False, "flaw_categories": [], "error": "boom", "api_calls": 1} for ck, _, _ in items}

    monkeypatch.setattr(wc_audit_disagreements, "_run_batch_wc", _fail_batch)
    out_dir = tmp_path / "out"
    with pytest.raises(RuntimeError, match="Fail-closed"):
        wc_audit_disagreements.main(
            [
                "--mode",
                "dev-scorecard",
                "--guard-ids",
                str(guard_p),
                "--out-dir",
                str(out_dir),
                "--dev-tasks",
                f"spider_dev={tasks_p}",
                "--split-quotas",
                "spider_dev=1",
                "--arm-rollouts",
                f"bare:spider_dev={roll_p}",
            ]
        )
    assert not (out_dir / "wc_dev_scorecard_receipt.json").exists()


def test_bricks_reproduce_sh_runs_twice_with_unique_output_dirs(tmp_path: Path) -> None:
    """Running scripts/ft_nemotron_bounded_reft/reproduce.sh twice writes distinct output_dirs so run 2 never collides."""
    ruamel_yaml = pytest.importorskip("ruamel.yaml")

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    train_bytes = b'{"messages":[{"role":"user","content":"q"},{"role":"assistant","content":"SELECT 1"}]}\n'
    wc_bytes = b'{"prompt":"q","chosen":"SELECT 1","rejected":"SELECT 0"}\n'
    (data_dir / "train.jsonl").write_bytes(train_bytes)
    (data_dir / "wc_contrastive.jsonl").write_bytes(wc_bytes)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log_path = tmp_path / "sft_calls.jsonl"
    py_stub = bin_dir / "python"
    py_stub.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
if [ "${{1:-}}" = "scripts/training/sft.py" ]; then
  exec "{sys.executable}" - "$2" "{log_path}" <<'PY'
import json, sys
from pathlib import Path
from ruamel.yaml import YAML
cfg = YAML(typ="safe").load(Path(sys.argv[1]))
out_dir = Path(cfg["output_dir"])
if out_dir.exists() and any(out_dir.iterdir()):
    raise SystemExit(f"Non-empty output_dir: {{out_dir}}")
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "brick.safetensors").write_bytes(b"ok")
with Path(sys.argv[2]).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"output_dir": str(out_dir), "dataset": cfg["dataset"], "wc": cfg["bricks_wc_contrastive_path"]}}) + "\\n")
PY
fi
exec "{sys.executable}" "$@"
""",
        encoding="utf-8",
    )
    py_stub.chmod(0o755)
    if not os.access(py_stub, os.X_OK):
        pytest.skip("tmp_path cannot execute stub scripts")

    bash = shutil.which("bash")
    assert bash is not None
    script = REPO_ROOT / "scripts" / "ft_nemotron_bounded_reft" / "reproduce.sh"
    base_env = {
        "PATH": os.pathsep.join((str(bin_dir), "/usr/bin", "/bin")),
        "DATA_DIR": str(data_dir),
        "TRAIN_SHA256": hashlib.sha256(train_bytes).hexdigest(),
        "WC_CONTRASTIVE_SHA256": hashlib.sha256(wc_bytes).hexdigest(),
        "TMPDIR": str(tmp_path),
    }

    # Two default runs back-to-back must pick distinct scratch output_dirs outside checkout and both exit 0.
    created_dirs: list[Path] = []
    try:
        for _ in range(2):
            proc = subprocess.run(
                [bash, str(script)],
                cwd=tmp_path,
                env=base_env,
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )
            assert proc.returncode == 0, proc.stderr
            assert "trained adapter: " in proc.stdout
            out_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("trained adapter: ")][-1]
            out_path = Path(out_line.removeprefix("trained adapter: ").strip())
            assert out_path.is_absolute() and str(out_path).startswith(str(tmp_path))
            created_dirs.append(out_path)
        records = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(records) == 2
        assert records[0]["output_dir"] != records[1]["output_dir"]
        assert records[0]["dataset"] == [str(data_dir / "train.jsonl")]
        assert records[0]["wc"] == str(data_dir / "wc_contrastive.jsonl")
        assert ruamel_yaml.YAML(typ="safe").load(
            REPO_ROOT / "examples/sft/nemotron_h/nemotron-3.5-lightning-bounded-reft-sql.yaml"
        )

        # Pinned SHA-256 verification must fail closed when a local dataset file does not match.
        bad_env = {**base_env, "TRAIN_SHA256": "0" * 64}
        bad_proc = subprocess.run(
            [bash, str(script)],
            cwd=tmp_path,
            env=bad_env,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert bad_proc.returncode != 0
        assert "SHA-256 mismatch" in bad_proc.stderr
    finally:
        for d in created_dirs:
            if d.is_dir():
                shutil.rmtree(d, ignore_errors=True)


def test_wc_cache_key_binds_guard_prompt_and_reply() -> None:
    """Changing guard digest, prompt, buggy SQL, or candidate reply must invalidate the WC cache key."""
    base_task = {
        "task_id": "t1",
        "db_id": "db1",
        "prompt_bare": "Fix query A",
        "buggy_sql": "SELECT 1",
    }
    k0 = wc_audit_disagreements._build_wc_cache_key("dev", guard_ids_sha256="aaa", task=base_task, reply="SELECT 2")
    assert k0 != wc_audit_disagreements._build_wc_cache_key(
        "dev", guard_ids_sha256="bbb", task=base_task, reply="SELECT 2"
    )
    assert k0 != wc_audit_disagreements._build_wc_cache_key(
        "dev", guard_ids_sha256="aaa", task={**base_task, "prompt_bare": "Fix query B"}, reply="SELECT 2"
    )
    assert k0 != wc_audit_disagreements._build_wc_cache_key(
        "dev", guard_ids_sha256="aaa", task={**base_task, "buggy_sql": "SELECT 9"}, reply="SELECT 2"
    )
    assert k0 != wc_audit_disagreements._build_wc_cache_key(
        "dev", guard_ids_sha256="aaa", task=base_task, reply="SELECT 3"
    )


def test_judge_eval_brick_expected_sha256_fails_closed(tmp_path: Path) -> None:
    """--expected-brick-sha256 must fail closed before loading the model if the brick digest differs."""
    brick = tmp_path / "brick.safetensors"
    brick.write_bytes(b"not-the-champion")
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text('{"task_id":"t1"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="BRICKS checkpoint SHA-256 mismatch"):
        judge_eval_brick.main(
            [
                "--model",
                str(brick),
                "--tasks",
                str(tasks),
                "--expected-brick-sha256",
                judge_eval_brick.LOCKED_CHAMPION_BRICK_SHA256,
                "--out-dir",
                str(tmp_path / "out"),
            ]
        )
    with pytest.raises(ValueError, match="requires a BRICKS adapter target"):
        judge_eval_brick.main(
            [
                "--model",
                judge_eval_brick.DEFAULT_MODEL,
                "--tasks",
                str(tasks),
                "--expected-brick-sha256",
                "",
                "--out-dir",
                str(tmp_path / "out"),
            ]
        )
    with pytest.raises(ValueError, match="non-empty SHA-256"):
        judge_eval_brick.main(
            [
                "--model",
                str(brick),
                "--tasks",
                str(tasks),
                "--expected-brick-sha256",
                "",
                "--out-dir",
                str(tmp_path / "out"),
            ]
        )


def test_judge_public_model_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Hub model pages and IDs resolve to the same pinned, anonymous downloads."""
    import huggingface_hub  # noqa: PLC0415

    seen = []

    def download(*, repo_id: str, filename: str, revision: str, token: bool) -> str:
        assert token is False
        seen.append((repo_id, filename, revision))
        return str(tmp_path / filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    resolve = judge_eval_brick.resolve_model_target
    assert resolve(f"https://huggingface.co/{judge_eval_brick.DEFAULT_MODEL}/") == ("bare", None)
    for value in ("org/adapter", "https://huggingface.co/org/adapter/", "https://www.huggingface.co/org/adapter"):
        seen.clear()
        assert resolve(value, brick_revision="abc123") == ("trained", tmp_path / "brick.safetensors")
        assert seen == [("org/adapter", name, "abc123") for name in ("brick.safetensors", "brick.safetensors.sha256")]
    seen.clear()
    for value in (
        "https://huggingface.co/org/adapter/tree/other",
        "https://example.com/org/adapter",
        "http://huggingface.co/org/adapter",
        "https://huggingface.co/org/..",
        "https://huggingface.co/../adapter",
    ):
        with pytest.raises(ValueError, match="model URL"):
            resolve(value)
    for value in ("org/..", "org/.", "org/", "org/a?x=1", "org/adapter#main"):
        with pytest.raises(ValueError, match="repo ID"):
            resolve(value)
    assert not seen


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
