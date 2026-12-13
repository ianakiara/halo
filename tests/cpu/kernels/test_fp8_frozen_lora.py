"""Unit and parity tests for unified rowwise FP8 frozen-base LoRA, fused activations, head CE, and decoder graphs."""

from __future__ import annotations

import gc
import inspect
import logging
import sys
import types
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import CheckpointPolicy, checkpoint

from halo.env import env_pinned, sft_row_split_target_tokens_override
from halo.kernels import fp8_frozen_lora as fp8_mod
from halo.kernels.fp8_frozen_lora import (
    FP8FrozenWeight,
    dequantize_fp8_tensors,
    dequantize_fp8_weight,
    fp8_frozen_mm,
    fp8_linear_fallback,
    fp8_lora_linear,
    fp8_packed_lora_projection,
    quantize_frozen_weight_fp8,
    quantize_rowwise_fp8,
    quantize_rowwise_fp8_cat,
)
from halo.kernels.fused_glu import silu_mul_eager
from halo.kernels.fused_softcap_ce import (
    _SINGLE_PASS_BUFFER_BYTES,
    _SINGLE_PASS_MEDIUM_BUFFER_BYTES,
    fused_chunked_softcap_cross_entropy,
)
from halo.kernels.gated_sigmoid import fused_gated_sigmoid
from halo.kernels.lora_addmm import grad_h_and_wb, peft_lora_forward
from halo.kernels.lora_philox import (
    philox_graph_seed_context,
    philox_lora_a_fwd,
    philox_lora_dwa,
    philox_lora_dx_add_,
    supports_philox_lora,
)
from halo.models import kernel_warmups as kw_mod
from halo.models.attention import fa4_entry_points as fa4_ep_mod
from halo.models.families import muse_glimmer as mg_mod
from halo.models.families import muse_glimmer_graph as mg_graph_mod
from halo.models.families.muse_glimmer import (
    _QKV_GATE_PROJECTIONS,
    _activation_dtype,
    _frozen_linear_weight,
    _MuseGlimmerSelectiveRecompute,
    _pack_lora_projections,
    _quantize_packed_group_fp8,
    _quantize_single_proj_fp8,
    _restore_fp8_state,
)
from halo.models.families.muse_glimmer_graph import (
    MuseGlimmerDecoderGraphRunner,
    _CapturedDecoderGraph,
)
from halo.models.selective_recompute import (
    _item_bytes_per_token,
    build_frozen_mm_policy,
)
from halo.optimizers import adamw_bf16 as adamw_bf16_mod


def _make_lora(
    in_f: int, out_f: int, rank: int = 8, *, alpha: int = 16, dropout: float = 0.0, dtype=torch.bfloat16
) -> LoraLinear:
    base = nn.Linear(in_f, out_f, bias=False, dtype=dtype)
    base.weight.requires_grad_(False)
    cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout)
    mod = LoraLinear(base, "default", r=rank, lora_alpha=alpha, lora_dropout=dropout, config=cfg)
    with torch.no_grad():
        nn.init.normal_(mod.lora_A["default"].weight, std=0.05)
        nn.init.normal_(mod.lora_B["default"].weight, std=0.05)
    mod.lora_A["default"].weight.data = mod.lora_A["default"].weight.data.to(dtype)
    mod.lora_B["default"].weight.data = mod.lora_B["default"].weight.data.to(dtype)
    return mod


def _reference_lora_bf16(x: torch.Tensor, base_w: torch.Tensor, adapters: list[LoraLinear], tail_w=None):
    out = F.linear(x, base_w)
    widths = [m.lora_B["default"].out_features for m in adapters]
    if tail_w is not None:
        widths.append(tail_w.size(0))
    chunks = list(out.split(widths, dim=-1))
    for i, m in enumerate(adapters):
        h = F.linear(x, m.lora_A["default"].weight)
        chunks[i] = chunks[i] + float(m.scaling["default"]) * F.linear(h, m.lora_B["default"].weight)
    return tuple(chunks)


def test_quantize_rowwise_fp8_and_zero_row():
    torch.manual_seed(0)
    x = torch.randn(5, 64, dtype=torch.bfloat16)
    x[2].zero_()
    x[4].fill_(1e-35)
    q, s = quantize_rowwise_fp8(x)
    assert q.dtype == torch.float8_e4m3fn
    assert s.dtype == torch.float32 and s.shape == (5, 1)
    assert torch.isfinite(s).all() and (s > 0).all()
    assert (q[2].float() == 0).all()
    recon = q.float() * s
    rel = (recon[0] - x[0].float()).norm() / x[0].float().norm()
    assert rel < 0.08


def test_quantize_rowwise_fp8_cat_matches_concat():
    torch.manual_seed(1)
    slices = tuple(torch.randn(7, w, dtype=torch.bfloat16) for w in (16, 8, 8, 16))
    q1, s1 = quantize_rowwise_fp8_cat(slices)
    q2, s2 = quantize_rowwise_fp8(torch.cat(slices, dim=-1))
    assert torch.equal(q1.view(torch.uint8), q2.view(torch.uint8))
    assert torch.equal(s1, s2)


@pytest.mark.parametrize("seq", [1, 17, 64, 127, 513])
def test_fp8_lora_single_and_packed_odd_shapes(seq: int):
    torch.manual_seed(seq)
    k = 64
    q_m = _make_lora(k, 32)
    k_m = _make_lora(k, 16)
    v_m = _make_lora(k, 16)
    tail = torch.randn(32, k, dtype=torch.bfloat16)
    packed_w = torch.cat([q_m.base_layer.weight, k_m.base_layer.weight, v_m.base_layer.weight, tail], dim=0)
    fp8_w = quantize_frozen_weight_fp8(packed_w)
    deq_w = dequantize_fp8_weight(fp8_w)

    x_fp8 = torch.randn(1, seq, k, dtype=torch.bfloat16, requires_grad=True)
    x_ref = x_fp8.detach().clone().requires_grad_(True)
    outs = fp8_lora_linear(
        x_fp8,
        fp8_w,
        ((q_m, "default"), (k_m, "default"), (v_m, "default")),
        split_outputs=True,
        frozen_tail_width=32,
    )
    assert isinstance(outs, tuple) and len(outs) == 4
    loss = sum((o.float() * (i + 1) * 0.1).sum() for i, o in enumerate(outs))
    loss.backward()
    grads_fp8 = (
        x_fp8.grad.float().clone(),
        *(m.lora_A["default"].weight.grad.float().clone() for m in (q_m, k_m, v_m)),
        *(m.lora_B["default"].weight.grad.float().clone() for m in (q_m, k_m, v_m)),
    )
    for m in (q_m, k_m, v_m):
        m.zero_grad(set_to_none=True)

    ref_outs = _reference_lora_bf16(x_ref, deq_w, [q_m, k_m, v_m], tail_w=tail)
    ref_loss = sum((o.float() * (i + 1) * 0.1).sum() for i, o in enumerate(ref_outs))
    ref_loss.backward()
    grads_ref = (
        x_ref.grad.float(),
        *(m.lora_A["default"].weight.grad.float() for m in (q_m, k_m, v_m)),
        *(m.lora_B["default"].weight.grad.float() for m in (q_m, k_m, v_m)),
    )
    for o, r in zip(outs, ref_outs, strict=True):
        assert F.cosine_similarity(o.float().flatten(), r.float().flatten(), dim=0) > 0.995
    for gf, gr in zip(grads_fp8, grads_ref, strict=True):
        assert F.cosine_similarity(gf.flatten(), gr.flatten(), dim=0) > 0.99

    # Partial-output autograd (only first slice used -> remaining grad_outs are None) must not crash
    x_part = x_fp8.detach().clone().requires_grad_(True)
    part_outs = fp8_lora_linear(
        x_part,
        fp8_w,
        ((q_m, "default"), (k_m, "default"), (v_m, "default")),
        split_outputs=True,
        frozen_tail_width=32,
    )
    (gx_part,) = torch.autograd.grad(part_outs[0].sum(), (x_part,))
    assert gx_part.shape == x_part.shape and torch.isfinite(gx_part).all()


@pytest.mark.parametrize("seq", [17, 64, 127])
def test_fp8_fused_swiglu_down_proj_exact_parity(seq: int):
    torch.manual_seed(100 + seq)
    inter, hidden = 48, 32
    down = _make_lora(inter, hidden)
    fp8_w = quantize_frozen_weight_fp8(down.base_layer.weight)

    gate_up_fused = torch.randn(1, seq, 2 * inter, dtype=torch.bfloat16, requires_grad=True)
    gate_up_sep = gate_up_fused.detach().clone().requires_grad_(True)
    g_out = torch.randn(1, seq, hidden, dtype=torch.bfloat16)

    out_fused = fp8_lora_linear(gate_up_fused, fp8_w, ((down, "default"),), act_kind="swiglu")
    assert out_fused is not None
    out_fused.backward(g_out)
    gf_in = gate_up_fused.grad.clone()
    gf_wa = down.lora_A["default"].weight.grad.clone()
    gf_wb = down.lora_B["default"].weight.grad.clone()
    down.zero_grad(set_to_none=True)

    act_sep = silu_mul_eager(*gate_up_sep.chunk(2, dim=-1))
    out_sep = fp8_lora_linear(act_sep, fp8_w, ((down, "default"),))
    out_sep.backward(g_out)

    assert torch.equal(out_fused, out_sep)
    assert torch.equal(gf_in, gate_up_sep.grad)
    assert torch.equal(gf_wa, down.lora_A["default"].weight.grad)
    assert torch.equal(gf_wb, down.lora_B["default"].weight.grad)


@pytest.mark.parametrize("strided_gate", [False, True])
def test_fp8_fused_gated_sigmoid_o_proj_exact_parity(strided_gate: bool):
    torch.manual_seed(200 + int(strided_gate))
    q_dim, hidden = 32, 48
    o_proj = _make_lora(q_dim, hidden)
    fp8_w = quantize_frozen_weight_fp8(o_proj.base_layer.weight)

    attn_fused = torch.randn(2, 17, q_dim, dtype=torch.bfloat16, requires_grad=True)
    attn_sep = attn_fused.detach().clone().requires_grad_(True)
    if strided_gate:
        qkvg_fused = torch.randn(2, 17, 2 * q_dim + 16, dtype=torch.bfloat16, requires_grad=True)
        qkvg_sep = qkvg_fused.detach().clone().requires_grad_(True)
        gate_fused = qkvg_fused[..., -q_dim:]
        gate_sep = qkvg_sep[..., -q_dim:]
        assert not gate_fused.is_contiguous()
    else:
        gate_fused = torch.randn(2, 17, q_dim, dtype=torch.bfloat16, requires_grad=True)
        gate_sep = gate_fused.detach().clone().requires_grad_(True)
        qkvg_fused, qkvg_sep = gate_fused, gate_sep
    g_out = torch.randn(2, 17, hidden, dtype=torch.bfloat16)

    out_fused = fp8_lora_linear(
        attn_fused, fp8_w, ((o_proj, "default"),), act_kind="gated_sigmoid", act_gate=gate_fused
    )
    assert out_fused is not None
    out_fused.backward(g_out)
    gf_x, gf_g = attn_fused.grad.clone(), qkvg_fused.grad.clone()
    gf_wa, gf_wb = o_proj.lora_A["default"].weight.grad.clone(), o_proj.lora_B["default"].weight.grad.clone()
    o_proj.zero_grad(set_to_none=True)

    out_sep = fp8_lora_linear(fused_gated_sigmoid(attn_sep, gate_sep), fp8_w, ((o_proj, "default"),))
    out_sep.backward(g_out)

    assert torch.equal(out_fused, out_sep)
    assert torch.equal(gf_x, attn_sep.grad)
    assert torch.equal(gf_g, qkvg_sep.grad)
    assert torch.equal(gf_wa, o_proj.lora_A["default"].weight.grad)
    assert torch.equal(gf_wb, o_proj.lora_B["default"].weight.grad)


def test_fp8_linear_fallback_and_selective_policy():
    w = torch.randn(32, 64, dtype=torch.bfloat16)
    fp8_w = quantize_frozen_weight_fp8(w)
    x = torch.randn(2, 13, 64, dtype=torch.bfloat16)
    with torch.no_grad():
        y = fp8_linear_fallback(x, fp8_w)
    assert y.shape == (2, 13, 32) and y.dtype == torch.bfloat16
    assert _activation_dtype(fp8_w.w_fwd) == torch.bfloat16
    assert _item_bytes_per_token(fp8_w.w_fwd) == 32 * 2

    policy = build_frozen_mm_policy([fp8_w.w_fwd])
    assert policy(None, fp8_frozen_mm._opoverload, x.reshape(-1, 64), fp8_w.w_fwd, fp8_w.scale_fwd, False) is (
        CheckpointPolicy.MUST_SAVE
    )
    assert (
        policy(None, fp8_packed_lora_projection._opoverload, x.reshape(-1, 64), fp8_w.w_fwd, fp8_w.scale_fwd)
        is CheckpointPolicy.MUST_SAVE
    )
    other = torch.empty((32, 64), dtype=torch.float8_e4m3fn)
    assert policy(None, fp8_frozen_mm._opoverload, x.reshape(-1, 64), other, fp8_w.scale_fwd, False) is (
        CheckpointPolicy.PREFER_RECOMPUTE
    )


def test_fused_softcap_ce_cpu_sideband_zero_sync():
    torch.manual_seed(7)
    hidden = torch.randn(2, 16, 32, dtype=torch.bfloat16, requires_grad=True)
    hidden_ref = hidden.detach().clone().requires_grad_(True)
    weight = torch.randn(64, 32, dtype=torch.bfloat16)
    targets = torch.randint(0, 64, (2, 16), dtype=torch.long)
    targets[:, :5] = -100
    flat_t = targets.reshape(-1)
    kept_idx = (flat_t != -100).nonzero().squeeze(1)
    kept_t = flat_t.index_select(0, kept_idx)

    loss_sb, correct_sb, ent_sb = fused_chunked_softcap_cross_entropy(
        hidden,
        weight,
        targets,
        softcap=20.0,
        logit_scale=0.196,
        chunk_size=2048,
        return_entropy=True,
        kept_indices_cpu=kept_idx,
        kept_targets_cpu=kept_t,
        targets_validated=True,
        return_correct_count=True,
    )
    loss_sb.backward()

    loss_ref, pred_ref, ent_ref = fused_chunked_softcap_cross_entropy(
        hidden_ref,
        weight,
        targets,
        softcap=20.0,
        logit_scale=0.196,
        chunk_size=1280,
        return_entropy=True,
    )
    loss_ref.backward()

    assert torch.allclose(loss_sb, loss_ref, atol=1e-5, rtol=1e-5)
    assert int(correct_sb.item()) == int((pred_ref == targets).sum().item())
    assert torch.allclose(ent_sb, ent_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(hidden.grad, hidden_ref.grad, atol=1e-4, rtol=1e-4)


class _ToyLayer(nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.w = nn.Parameter(torch.randn(dim, dim, dtype=torch.float32) * 0.1)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        return x @ self.w + 0.05 * cos.mean(dim=-1, keepdim=True) - 0.02 * sin.mean(dim=-1, keepdim=True)


def _mock_capture(run_stack, hidden_states, cos, sin, params, key, init_seed):
    static_in = hidden_states.detach().clone().requires_grad_(True)
    static_cos = cos.detach().clone()
    static_sin = sin.detach().clone()
    step_seed_buf = torch.tensor([init_seed], dtype=torch.int32)
    static_out = torch.empty_like(hidden_states)
    static_grad_out = torch.zeros_like(hidden_states)
    static_grad_in = torch.zeros_like(hidden_states)
    static_dparams = tuple(torch.zeros_like(p) for p in params)
    state: dict = {"fwd_calls": 0, "bwd_calls": 0}

    def fwd_replay():
        state["fwd_calls"] += 1
        with torch.enable_grad():
            inp = static_in.detach().requires_grad_(True)
            out = run_stack(inp, static_cos, static_sin)
            state["inp"] = inp
            state["out"] = out
            static_out.copy_(out.detach())

    def bwd_replay():
        state["bwd_calls"] += 1
        grads = torch.autograd.grad(state["out"], (state["inp"], *params), static_grad_out)
        static_grad_in.copy_(grads[0].detach())
        for buf, g in zip(static_dparams, grads[1:], strict=True):
            buf.copy_(g.detach())

    return _CapturedDecoderGraph(
        key=key,
        device=hidden_states.device,
        params=params,
        param_ptrs=tuple(p.data_ptr() for p in params),
        static_in=static_in,
        static_cos=static_cos,
        static_sin=static_sin,
        static_out=static_out,
        static_grad_out=static_grad_out,
        static_grad_in=static_grad_in,
        static_dparams=static_dparams,
        step_seed_buf=step_seed_buf,
        fwd_graph=SimpleNamespace(replay=fwd_replay, state=state),
        bwd_graph=SimpleNamespace(replay=bwd_replay, state=state),
        grad_anchor=torch.empty(0, device=hidden_states.device, requires_grad=True),
    )


def test_decoder_graph_runner_zero_copy_single_chunk_and_persistent_slab_multi_chunk():
    torch.manual_seed(42)
    layers = (_ToyLayer(16), _ToyLayer(16))
    norm = nn.LayerNorm(16)
    runner = MuseGlimmerDecoderGraphRunner(capture_fn=_mock_capture, min_eager_steps=1, require_cuda=False)

    def run_stack(h, c, s):
        for layer in layers:
            h = layer(h, c, s)
        return norm(h)

    x1 = torch.randn(1, 8, 16, requires_grad=True)
    cos = torch.ones(1, 8, 16)
    sin = torch.zeros(1, 8, 16)

    # Step 0: eager warmup
    runner.run(layers, norm, run_stack, x1, cos, sin).sum().backward()
    runner.on_step_end()
    assert runner._entry is None
    for p in (*layers[0].parameters(), *layers[1].parameters(), *norm.parameters()):
        p.grad = None

    # Step 1: capture + zero-copy single-chunk replay
    x2 = torch.randn(1, 8, 16, requires_grad=True)
    y_g = runner.run(layers, norm, run_stack, x2, cos, sin)
    y_g.sum().backward()
    entry = runner._entry
    assert entry is not None and entry.accum_slab is None
    for p, sg in zip(entry.params, entry.static_dparams, strict=True):
        assert p.grad is sg  # ZERO-COPY on single-chunk!

    # Compare vs eager reference
    saved_g = [p.grad.clone() for p in entry.params]
    saved_gx = x2.grad.clone()
    for p in entry.params:
        p.grad = None
    x2_ref = x2.detach().clone().requires_grad_(True)
    run_stack(x2_ref, cos, sin).sum().backward()
    assert torch.allclose(saved_gx, x2_ref.grad, atol=1e-5)
    for g, p in zip(saved_g, entry.params, strict=True):
        assert torch.allclose(g, p.grad, atol=1e-5)
    for p in entry.params:
        p.grad = None
    runner.on_step_end()

    # Step 2: 3-chunk accumulation (chunk 0 binds static_dparams, chunk 1 allocates persistent slab, chunk 2 reuses it)
    chunks = [torch.randn(1, 8, 16, requires_grad=True) for _ in range(3)]
    for i, xc in enumerate(chunks):
        runner.run(layers, norm, run_stack, xc, cos, sin).sum().backward()
        if i == 0:
            assert entry.accum_slab is None
        elif i == 1:
            assert entry.accum_slab is not None
            slab_ptr = entry.accum_slab.data_ptr()
        else:
            assert entry.accum_slab.data_ptr() == slab_ptr
    multi_grads = [p.grad.clone() for p in entry.params]
    for p in entry.params:
        p.grad = None
    for xc in chunks:
        run_stack(xc.detach().requires_grad_(True), cos, sin).sum().backward()
    for mg, p in zip(multi_grads, entry.params, strict=True):
        assert torch.allclose(mg, p.grad, atol=1e-5)
    runner.on_step_end()

    # Step 3: zero_grad(set_to_none=False) safety
    for p in entry.params:
        p.grad = None
    runner.run(layers, norm, run_stack, chunks[0].detach().requires_grad_(True), cos, sin).sum().backward()
    for p in entry.params:
        p.grad.zero_()
    runner.run(layers, norm, run_stack, chunks[1].detach().requires_grad_(True), cos, sin).sum().backward()
    z_grads = [p.grad.clone() for p in entry.params]
    for p in entry.params:
        p.grad = None
    run_stack(chunks[1].detach().requires_grad_(True), cos, sin).sum().backward()
    for zg, p in zip(z_grads, entry.params, strict=True):
        assert torch.allclose(zg, p.grad, atol=1e-5)


def test_decoder_graph_runner_guards_and_eviction():
    layers = (_ToyLayer(16),)
    norm = nn.LayerNorm(16)
    runner = MuseGlimmerDecoderGraphRunner(capture_fn=_mock_capture, min_eager_steps=0, require_cuda=False)

    def run_stack(h, c, s):
        return norm(layers[0](h, c, s))

    # Post-accumulate grad hook disables capture cleanly
    handle = layers[0].w.register_post_accumulate_grad_hook(lambda _p: None)
    x = torch.randn(1, 8, 16, requires_grad=True)
    cos, sin = torch.ones(1, 8, 16), torch.zeros(1, 8, 16)
    runner.run(layers, norm, run_stack, x, cos, sin).sum().backward()
    assert runner._entry is None
    handle.remove()

    # Capture primary shape, survive 1 tail miss, evict after 2 consecutive step misses
    for p in (*layers[0].parameters(), *norm.parameters()):
        p.grad = None
    runner.run(layers, norm, run_stack, x.detach().requires_grad_(True), cos, sin).sum().backward()
    assert runner._entry is not None
    runner.on_step_end()
    # One miss step keeps entry
    x_alt = torch.randn(1, 4, 16, requires_grad=True)
    runner.run(layers, norm, run_stack, x_alt, torch.ones(1, 4, 16), torch.zeros(1, 4, 16)).sum().backward()
    runner.on_step_end()
    assert runner._entry is not None
    # Second consecutive miss step releases entry (detaching bound grads first!)
    runner.run(
        layers, norm, run_stack, x_alt.detach().requires_grad_(True), torch.ones(1, 4, 16), torch.zeros(1, 4, 16)
    ).sum().backward()
    runner.on_step_end()
    assert runner._entry is None


def test_decoder_graph_runner_input_without_requires_grad():
    torch.manual_seed(99)
    layers = (_ToyLayer(16),)
    norm = nn.LayerNorm(16)
    runner = MuseGlimmerDecoderGraphRunner(capture_fn=_mock_capture, min_eager_steps=0, require_cuda=False)

    def run_stack(h, c, s):
        return norm(layers[0](h, c, s))

    x_nograd = torch.randn(1, 8, 16, requires_grad=False)
    cos, sin = torch.ones(1, 8, 16), torch.zeros(1, 8, 16)
    out_g = runner.run(layers, norm, run_stack, x_nograd, cos, sin)
    assert out_g.requires_grad and out_g.grad_fn is not None
    out_g.sum().backward()
    assert x_nograd.grad is None
    g_graph = [p.grad.clone() for p in (*layers[0].parameters(), *norm.parameters())]
    for p in (*layers[0].parameters(), *norm.parameters()):
        p.grad = None

    run_stack(x_nograd, cos, sin).sum().backward()
    for gg, p in zip(g_graph, (*layers[0].parameters(), *norm.parameters()), strict=True):
        assert torch.allclose(gg, p.grad, atol=1e-5)


def test_row_split_target_override_env_handling():
    with env_pinned("HALO_SFT_ROW_SPLIT_TARGET_TOKENS", ""):
        assert sft_row_split_target_tokens_override() is None
    with env_pinned("HALO_SFT_ROW_SPLIT_TARGET_TOKENS", "4096"):
        assert sft_row_split_target_tokens_override() == 4096
    with patch.dict("os.environ", {}, clear=False), env_pinned("HALO_SFT_ROW_SPLIT_TARGET_TOKENS", "   "):
        assert sft_row_split_target_tokens_override() is None


def test_fp8_philox_call_signatures_and_graph_tuple_seed():
    # Guard against swapped (seed, p) args against the real lora_philox signatures.
    assert list(inspect.signature(philox_lora_a_fwd).parameters)[2:4] == ["seed", "p"]
    assert list(inspect.signature(philox_lora_dx_add_).parameters)[3:5] == ["seed", "p"]
    assert list(inspect.signature(philox_lora_dwa).parameters)[2:4] == ["seed", "p"]

    torch.manual_seed(301)
    k = 64
    q_m = _make_lora(k, 32, rank=16, dropout=0.05)
    k_m = _make_lora(k, 16, rank=16, dropout=0.05)
    packed_w = torch.cat([q_m.base_layer.weight, k_m.base_layer.weight], dim=0)
    fp8_w = quantize_frozen_weight_fp8(packed_w)
    calls: list[tuple[str, object, object]] = []

    def mock_a_fwd(x_2d, w_a_list, seed, p):
        assert isinstance(p, float) and abs(p - 0.05) < 1e-6, f"swapped p={p!r}"
        assert isinstance(seed, (int, tuple)), f"bad seed={seed!r}"
        calls.append(("fwd", seed, p))
        return tuple(torch.mm(x_2d, w.t()) for w in w_a_list)

    def mock_dx_add_(dx_2d, dh_list, w_a_list, seed, p):
        assert isinstance(p, float) and abs(p - 0.05) < 1e-6, f"swapped p={p!r}"
        assert isinstance(seed, (int, tuple)), f"bad seed={seed!r}"
        calls.append(("dx", seed, p))
        for dh, w in zip(dh_list, w_a_list, strict=True):
            dx_2d.addmm_(dh, w)

    def mock_dwa(x_2d, dh_list, seed, p):
        assert isinstance(p, float) and abs(p - 0.05) < 1e-6, f"swapped p={p!r}"
        assert isinstance(seed, (int, tuple)), f"bad seed={seed!r}"
        calls.append(("dwa", seed, p))
        return tuple(torch.mm(dh.t(), x_2d) for dh in dh_list)

    with (
        patch("halo.kernels.fp8_frozen_lora.supports_philox_lora", return_value=True),
        patch("halo.kernels.fp8_frozen_lora.philox_lora_a_fwd", side_effect=mock_a_fwd),
        patch("halo.kernels.fp8_frozen_lora.philox_lora_dx_add_", side_effect=mock_dx_add_),
        patch("halo.kernels.fp8_frozen_lora.philox_lora_dwa", side_effect=mock_dwa),
    ):
        # 1) Eager int seed
        x1 = torch.randn(1, 16, k, dtype=torch.bfloat16, requires_grad=True)
        o1 = fp8_lora_linear(x1, fp8_w, ((q_m, "default"), (k_m, "default")), split_outputs=True)
        assert isinstance(o1, tuple)
        (o1[0].sum() + o1[1].sum()).backward()
        assert [c[0] for c in calls] == ["fwd", "dx", "dwa"]
        assert isinstance(calls[0][1], int) and calls[0][1] == calls[1][1] == calls[2][1]
        calls.clear()

        # 2) CUDA-Graph device-seed tuple (step_seed_buf, salt)
        seed_buf = torch.tensor([12345], dtype=torch.int32)
        with philox_graph_seed_context(seed_buf, start_salt=7):
            x2 = torch.randn(1, 16, k, dtype=torch.bfloat16, requires_grad=True)
            o2 = fp8_lora_linear(x2, fp8_w, ((q_m, "default"), (k_m, "default")), split_outputs=False)
            assert o2 is not None
            o2.sum().backward()
        assert [c[0] for c in calls] == ["fwd", "dx", "dwa"]
        assert isinstance(calls[0][1], tuple) and calls[0][1][1] == 7
        assert calls[0][1] == calls[1][1] == calls[2][1]

    # 3) On SM 8.9+ CUDA (e.g. pod Job 01), also exercise real Triton Philox kernels end-to-end with p=0.05.
    if torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9):
        dev = torch.device("cuda")
        assert supports_philox_lora(256, 1024, (16, 16), torch.bfloat16, dev)
        q_c = _make_lora(1024, 64, rank=16, dropout=0.05).to(dev)
        k_c = _make_lora(1024, 32, rank=16, dropout=0.05).to(dev)
        pw_c = quantize_frozen_weight_fp8(torch.cat([q_c.base_layer.weight, k_c.base_layer.weight], dim=0))

        # 3a) Eager int seed + split_outputs=False
        x_e = torch.randn(1, 256, 1024, device=dev, dtype=torch.bfloat16, requires_grad=True)
        out_e = fp8_lora_linear(x_e, pw_c, ((q_c, "default"), (k_c, "default")), split_outputs=False)
        assert out_e is not None and out_e.shape == (1, 256, 96)
        out_e.sum().backward()
        assert torch.isfinite(x_e.grad).all()
        assert torch.isfinite(q_c.lora_A["default"].weight.grad).all()
        assert torch.isfinite(q_c.lora_B["default"].weight.grad).all()
        q_c.zero_grad(set_to_none=True)
        k_c.zero_grad(set_to_none=True)

        # 3b) CUDA-Graph device-seed tuple + split_outputs=True
        x_c = torch.randn(1, 256, 1024, device=dev, dtype=torch.bfloat16, requires_grad=True)
        sb_c = torch.tensor([99], device=dev, dtype=torch.int32)
        with philox_graph_seed_context(sb_c, start_salt=0):
            out_c = fp8_lora_linear(x_c, pw_c, ((q_c, "default"), (k_c, "default")), split_outputs=True)
            assert isinstance(out_c, tuple) and len(out_c) == 2
            (out_c[0].sum() + out_c[1].sum()).backward()
        assert torch.isfinite(x_c.grad).all()
        assert torch.isfinite(q_c.lora_A["default"].weight.grad).all()
        assert torch.isfinite(q_c.lora_B["default"].weight.grad).all()


def test_fp8_autograd_grad_input_only_warmup_path():
    # Guard against swapped (need_h, need_wb) args to grad_h_and_wb!
    assert list(inspect.signature(grad_h_and_wb).parameters)[4:6] == ["need_h", "need_wb"]
    torch.manual_seed(302)
    k = 64
    q_m = _make_lora(k, 32)
    k_m = _make_lora(k, 16)
    # Freeze lora_B so ctx.needs_input_grad has need_wb=(False, False) while need_dh=(True, True)
    q_m.lora_B["default"].weight.requires_grad_(False)
    k_m.lora_B["default"].weight.requires_grad_(False)
    packed_w = quantize_frozen_weight_fp8(torch.cat([q_m.base_layer.weight, k_m.base_layer.weight], dim=0))

    # Packed input-only grad (need_wb=(False, False), need_dh=(True, True))
    x_p = torch.randn(1, 16, k, dtype=torch.bfloat16, requires_grad=True)
    outs = fp8_lora_linear(x_p, packed_w, ((q_m, "default"), (k_m, "default")), split_outputs=True)
    (gx_p,) = torch.autograd.grad(outs[0].sum() + outs[1].sum(), (x_p,))
    assert gx_p.shape == x_p.shape and torch.isfinite(gx_p).all()

    # Single + fused swiglu input-only grad with need_wb=(False,), need_dh=(True,)
    down = _make_lora(32, 48)
    down.lora_B["default"].weight.requires_grad_(False)
    down_w = quantize_frozen_weight_fp8(down.base_layer.weight)
    gu = torch.randn(1, 16, 64, dtype=torch.bfloat16, requires_grad=True)
    out_s = fp8_lora_linear(gu, down_w, ((down, "default"),), act_kind="swiglu")
    (ggu,) = torch.autograd.grad(out_s.sum(), (gu,))
    assert ggu.shape == gu.shape and torch.isfinite(ggu).all()

    # Weight-B-only grad (need_x=False, need_wa=(False,), need_wb=(True,))
    q_wb = _make_lora(k, 32)
    q_wb.lora_A["default"].weight.requires_grad_(False)
    single_w = quantize_frozen_weight_fp8(q_wb.base_layer.weight)
    x_no = torch.randn(1, 16, k, dtype=torch.bfloat16, requires_grad=False)
    out_wb = fp8_lora_linear(x_no, single_w, ((q_wb, "default"),))
    (g_wb,) = torch.autograd.grad(out_wb.sum(), (q_wb.lora_B["default"].weight,))
    assert g_wb.shape == q_wb.lora_B["default"].weight.shape and torch.isfinite(g_wb).all()


@pytest.fixture
def fp8_single_proj():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(306)
        owner = nn.Module()
        proj = owner.o_proj = _make_lora(32, 16, dropout=0.25)
        proj.update_layer("other", r=8, lora_alpha=16, config=LoraConfig(r=8, lora_alpha=16))
        nn.init.normal_(proj.lora_B["other"].weight, std=0.1)
        proj.set_adapter("default")
        proj.base_layer.lora_addmm_enabled = True
        reference = LoraLinear.forward
        with patch.object(LoraLinear, "forward", peft_lora_forward):
            state = _quantize_single_proj_fp8(owner, "o_proj", use_fast_accum=False)
            assert state is not None
            yield proj, state, reference


@pytest.mark.parametrize("case", ["strided", "dropout", "disabled", "switched", "multiple", "empty", "merged"])
def test_fp8_single_decline_matches_peft(fp8_single_proj, case):
    proj, state, reference = fp8_single_proj
    proj.train(case == "dropout")
    x = torch.randn(2, 16, 32, dtype=torch.bfloat16)
    if case == "strided":
        x = x.transpose(0, 1)
    elif case == "disabled":
        proj.enable_adapters(False)
    elif case == "switched":
        proj.set_adapter("other")
    elif case == "multiple":
        proj.set_adapter(["default", "other"])
    elif case == "empty":
        proj.set_adapter([])
    elif case == "merged":
        # Simulate PEFT's merged flag without attempting an in-place merge into FP8.
        proj.merged_adapters.append("default")

    assert fp8_lora_linear(x, state.fp8_weight, ((proj, state.name),)) is None
    # Replay the same mask in the small training batch that cannot fuse dropout.
    rng = torch.get_rng_state()
    expected = reference(proj, x)
    torch.set_rng_state(rng)
    torch.testing.assert_close(proj(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(4, 32), (4, 3, 32)])
def test_fp8_single_mixed_adapter_gradients(fp8_single_proj, shape):
    proj, state, reference = fp8_single_proj
    proj.set_adapter(["default", "other"])
    proj.eval()
    x = torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
    names = ["default", "other", "__base__", "other"]
    inputs = [x, *(p for p in proj.parameters() if p.requires_grad)]
    assert len(inputs) == 5  # x and both A/B pairs
    # Ordinary PEFT may update selected rows in place. Use a plain BF16 linear as its independent base.
    w = state.fp8_weight
    weight = (w.w_fwd.float() * w.scale_fwd.t()).to(x.dtype)
    with patch.object(proj.base_layer, "forward", lambda inp: F.linear(inp, weight)):
        expected = reference(proj, x, adapter_names=names)
    actual = proj(x, adapter_names=names)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    dy = torch.randn_like(expected)
    grads = torch.autograd.grad(actual, inputs, dy)
    torch.testing.assert_close(grads, torch.autograd.grad(expected, inputs, dy), rtol=0, atol=0)


def test_fp8_packed_group_direct_base_forward_and_eval_fallback():
    torch.manual_seed(303)

    class _Owner(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = _make_lora(64, 32)
            self.k_proj = _make_lora(64, 16)
            self.v_proj = _make_lora(64, 16)
            self.gate_proj = nn.Linear(64, 32, bias=False, dtype=torch.bfloat16)
            self.gate_proj.weight.requires_grad_(False)
            for m in (self.q_proj, self.k_proj, self.v_proj):
                m.base_layer.lora_addmm_enabled = True

    owner = _Owner()
    with patch.object(LoraLinear, "forward", peft_lora_forward):
        packed = _pack_lora_projections(owner, _QKV_GATE_PROJECTIONS)
        assert packed is not None
        state = _quantize_packed_group_fp8(owner, _QKV_GATE_PROJECTIONS, use_fast_accum=False)
        assert state is not None
        assert owner.q_proj.base_layer.weight.dtype == torch.float8_e4m3fn
        assert owner.gate_proj.weight.dtype == torch.float8_e4m3fn
        # _frozen_linear_weight must still recognize quantized base layers for planner / SAC pricing!
        assert _frozen_linear_weight(owner.q_proj) is owner.q_proj.base_layer.weight
        assert _frozen_linear_weight(owner.gate_proj) is owner.gate_proj.weight

        # Direct base_layer(x), eval/no-grad, and non-contiguous fallback must never crash on Float8_e4m3fn!
        owner.eval()
        x = torch.randn(2, 16, 64, dtype=torch.bfloat16)
        x_nc = x.transpose(0, 1)
        assert not x_nc.is_contiguous()
        with torch.no_grad():
            yq_base = owner.q_proj.base_layer(x)
            yk_base = owner.k_proj.base_layer(x)
            yg_tail = owner.gate_proj(x)
            yq_eval = owner.q_proj(x)
            yq_nc = owner.q_proj(x_nc)
        assert yq_base.shape == (2, 16, 32) and torch.isfinite(yq_base).all()
        assert yk_base.shape == (2, 16, 16) and torch.isfinite(yk_base).all()
        assert yg_tail.shape == (2, 16, 32) and torch.isfinite(yg_tail).all()
        assert yq_eval.shape == (2, 16, 32) and torch.isfinite(yq_eval).all()
        assert yq_nc.shape == (16, 2, 32) and torch.isfinite(yq_nc).all()

        _restore_fp8_state(state)
    assert owner.q_proj.base_layer.weight.dtype == torch.bfloat16
    assert owner.gate_proj.weight.dtype == torch.bfloat16
    assert "forward" not in vars(owner.q_proj.base_layer)
    assert "forward" not in vars(owner.gate_proj)


def test_fused_softcap_ce_medium_batch_2048_chunk_not_clamped():
    # For Muse-Glimmer vocab=202,048 BF16 (2 B/elem), medium batches (<=4096 kept rows) must allow chunk_size=2048.
    vocab, elem_bytes = 202_048, 2
    max_rows_med = (_SINGLE_PASS_MEDIUM_BUFFER_BYTES // (vocab * elem_bytes)) // 4 * 4
    max_rows_long = (_SINGLE_PASS_BUFFER_BYTES // (vocab * elem_bytes)) // 4 * 4
    assert max_rows_med >= 2048
    assert max_rows_long < 2048


def test_decoder_graph_runner_caches_params_and_detects_post_capture_hook():
    layers = (_ToyLayer(16),)
    norm = nn.LayerNorm(16)
    runner = MuseGlimmerDecoderGraphRunner(capture_fn=_mock_capture, min_eager_steps=0, require_cuda=False)

    def run_stack(h, c, s):
        return norm(layers[0](h, c, s))

    x = torch.randn(1, 8, 16, requires_grad=True)
    cos, sin = torch.ones(1, 8, 16), torch.zeros(1, 8, 16)
    with patch(
        "halo.models.families.muse_glimmer_graph._collect_trainable_params",
        wraps=__import__(
            "halo.models.families.muse_glimmer_graph", fromlist=["_collect_trainable_params"]
        )._collect_trainable_params,
    ) as spy:
        runner.run(layers, norm, run_stack, x, cos, sin).sum().backward()
        assert spy.call_count == 1
        runner.on_step_end()
        for p in (*layers[0].parameters(), *norm.parameters()):
            p.grad = None
        # Steady-state replay must NOT re-walk _collect_trainable_params!
        runner.run(layers, norm, run_stack, x.detach().requires_grad_(True), cos, sin).sum().backward()
        assert spy.call_count == 1
        runner.on_step_end()

    # Dynamic hook attached AFTER capture must invalidate the cached graph immediately!
    handle = layers[0].register_forward_hook(lambda _m, _i, o: o)
    for p in (*layers[0].parameters(), *norm.parameters()):
        p.grad = None
    runner.run(layers, norm, run_stack, x.detach().requires_grad_(True), cos, sin).sum().backward()
    assert runner._entry is None
    handle.remove()


def test_decoder_graph_runner_detaches_bound_grads_before_fwd_replay():
    # Simulates shared CUDA Graph pool reuse: fwd_graph.replay() clobbers static_dparams in place!
    # On Chunk 2 of multi-chunk row-split (1k8/2k5) or grad_accum > 1, Chunk 1's p.grad MUST be
    # detached into accum_slab BEFORE fwd_graph.replay() runs, otherwise Chunk 1's grads are corrupted.
    torch.manual_seed(304)
    layers = (_ToyLayer(16), _ToyLayer(16))
    norm = nn.LayerNorm(16)

    def clobbering_capture(run_stack, hidden_states, cos, sin, params, key, init_seed):
        entry = _mock_capture(run_stack, hidden_states, cos, sin, params, key, init_seed)
        orig_fwd = entry.fwd_graph.replay

        def clobbering_fwd():
            for buf in entry.static_dparams:
                buf.fill_(999.0)
            orig_fwd()

        entry.fwd_graph.replay = clobbering_fwd
        return entry

    runner = MuseGlimmerDecoderGraphRunner(capture_fn=clobbering_capture, min_eager_steps=0, require_cuda=False)

    def run_stack(h, c, s):
        for layer in layers:
            h = layer(h, c, s)
        return norm(h)

    cos, sin = torch.ones(1, 8, 16), torch.zeros(1, 8, 16)
    x1 = torch.randn(1, 8, 16, requires_grad=True)
    x2 = torch.randn(1, 8, 16, requires_grad=True)

    # Chunk 1: binds p.grad = static_dparams with zero copy
    runner.run(layers, norm, run_stack, x1, cos, sin).sum().backward()
    entry = runner._entry
    assert entry is not None and entry.accum_slab is None
    # Chunk 2: fwd_graph.replay() clobbers static_dparams -> must already be detached into accum_slab!
    runner.run(layers, norm, run_stack, x2, cos, sin).sum().backward()
    assert entry.accum_slab is not None
    got_grads = [p.grad.clone() for p in entry.params]

    for p in entry.params:
        p.grad = None
    run_stack(x1.detach().requires_grad_(True), cos, sin).sum().backward()
    run_stack(x2.detach().requires_grad_(True), cos, sin).sum().backward()
    for g_got, p in zip(got_grads, entry.params, strict=True):
        assert torch.allclose(g_got, p.grad, atol=1e-5)


def _collect_autograd_saved_tensors(grad_fn) -> list[torch.Tensor]:
    found: list[torch.Tensor] = []
    seen: set[int] = set()
    stack = [grad_fn]
    while stack:
        fn = stack.pop()
        if fn is None or id(fn) in seen:
            continue
        seen.add(id(fn))
        for attr in dir(fn):
            if attr.startswith("_saved_"):
                val = getattr(fn, attr, None)
                if isinstance(val, torch.Tensor):
                    found.append(val)
        if hasattr(fn, "saved_tensors"):
            found.extend(t for t in fn.saved_tensors if isinstance(t, torch.Tensor))
        for nxt, _ in getattr(fn, "next_functions", ()):
            if nxt is not None:
                stack.append(nxt)
    return found


def test_fp8_linear_fallback_autograd_saves_no_bf16_weight_and_parity(monkeypatch):
    # Regression test (red on v3.3, green on v3.4):
    # fp8_linear_fallback during training must NOT pin dequantized BF16 weights in autograd.
    torch.manual_seed(401)
    w = torch.randn(128, 64, dtype=torch.bfloat16)
    bias_init = torch.randn(128, dtype=torch.bfloat16)
    fp8_w = quantize_frozen_weight_fp8(w)
    w_deq = dequantize_fp8_weight(fp8_w)

    # Exercise both single-chunk and multi-chunk paths plus odd shapes (17, 64, 127).
    # Test 2-arg no-bias call first so red-on-v3.3 specifically proves autograd pinned a BF16 weight!
    for temp_cap in (32 << 20, 4096):
        monkeypatch.setattr(fp8_mod, "_DEQUANT_MAX_TEMP_BYTES", temp_cap, raising=False)
        for shape in ((1, 17, 64), (3, 64, 64), (1, 127, 64)):
            x0 = torch.randn(*shape, dtype=torch.bfloat16, requires_grad=True)
            y0 = fp8_linear_fallback(x0, fp8_w)
            saved0 = _collect_autograd_saved_tensors(y0.grad_fn)
            assert saved0, "Expected FP8 weight/scale saved for backward"
            assert all(t.dtype not in (torch.bfloat16, torch.float16) for t in saved0), (
                f"Autograd pinned dequantized weight tensor(s): {[(t.shape, t.dtype) for t in saved0]}"
            )
            allowed_ptrs = {fp8_w.w_fwd.untyped_storage().data_ptr(), fp8_w.scale_fwd.untyped_storage().data_ptr()}
            assert all(t.untyped_storage().data_ptr() in allowed_ptrs for t in saved0)

            grad_out = torch.randn_like(y0)
            y0.backward(grad_out)
            x0_ref = x0.detach().clone().requires_grad_(True)
            y0_ref = F.linear(x0_ref, w_deq)
            y0_ref.backward(grad_out)
            grad_atol = 1e-2 if temp_cap >= (32 << 20) else 1e-1
            assert torch.allclose(y0.detach(), y0_ref.detach(), atol=1e-2, rtol=1e-2)
            assert torch.allclose(x0.grad, x0_ref.grad, atol=grad_atol, rtol=2e-2)

            # Also verify optional bias gradient parity.
            x = x0.detach().clone().requires_grad_(True)
            bias = bias_init.clone().detach().requires_grad_(True)
            y = fp8_linear_fallback(x, fp8_w, bias)
            y.backward(grad_out)
            x_ref = x.detach().clone().requires_grad_(True)
            b_ref = bias_init.clone().detach().requires_grad_(True)
            y_ref = F.linear(x_ref, w_deq, b_ref)
            y_ref.backward(grad_out)
            assert torch.allclose(y.detach(), y_ref.detach(), atol=1e-2, rtol=1e-2)
            assert torch.allclose(x.grad, x_ref.grad, atol=grad_atol, rtol=2e-2)
            assert torch.allclose(bias.grad, b_ref.grad, atol=2e-2, rtol=2e-2)

    # Verify requires_grad=False input + non-reentrant gradient checkpointing + sliced packed base_layer.
    x_nograd = torch.randn(1, 64, 64, dtype=torch.bfloat16, requires_grad=False)
    y_nograd = fp8_linear_fallback(x_nograd, fp8_w)
    assert not y_nograd.requires_grad and y_nograd.shape == (1, 64, 128)

    x_ckpt = torch.randn(1, 64, 64, dtype=torch.bfloat16, requires_grad=True)
    y_ckpt = checkpoint(lambda inp: fp8_linear_fallback(inp, fp8_w), x_ckpt, use_reentrant=False)
    y_ckpt.sum().backward()
    assert x_ckpt.grad is not None and torch.isfinite(x_ckpt.grad).all()

    # Sliced packed base_layer forward (q_proj slice inside qkv_gate) saves zero BF16 weights.
    class _ToyAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = _make_lora(64, 32, dropout=0.05)
            self.k_proj = _make_lora(64, 16, dropout=0.05)
            self.v_proj = _make_lora(64, 16, dropout=0.05)
            self.gate_proj = nn.Linear(64, 32, bias=False, dtype=torch.bfloat16)
            self.gate_proj.weight.requires_grad_(False)
            for m in (self.q_proj, self.k_proj, self.v_proj):
                m.base_layer.lora_addmm_enabled = True

    owner = _ToyAttn()
    with patch.object(LoraLinear, "forward", peft_lora_forward):
        _pack_lora_projections(owner, _QKV_GATE_PROJECTIONS)
        state = _quantize_packed_group_fp8(owner, _QKV_GATE_PROJECTIONS, use_fast_accum=False)
        assert state is not None
        x_s = torch.randn(1, 64, 64, dtype=torch.bfloat16, requires_grad=True)
        yq = owner.q_proj.base_layer(x_s)
        saved_slice = _collect_autograd_saved_tensors(yq.grad_fn)
        assert all(t.dtype not in (torch.bfloat16, torch.float16) for t in saved_slice)
        yq.sum().backward()
        assert x_s.grad is not None and torch.isfinite(x_s.grad).all()
        _restore_fp8_state(state)


def test_dequantize_fp8_weight_chunked_bounded_temp_and_parity(monkeypatch):
    # Regression test (red on v3.3, green on v3.4):
    # dequantize_fp8_weight must chunk float32 temporaries below _DEQUANT_MAX_TEMP_BYTES with bit-exact parity.
    torch.manual_seed(402)
    cap_bytes = 8192
    monkeypatch.setattr(fp8_mod, "_DEQUANT_MAX_TEMP_BYTES", cap_bytes, raising=False)

    class _MaxFP32TempTracker(TorchDispatchMode):
        def __init__(self):
            self.max_fp32_bytes = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if isinstance(out, torch.Tensor) and out.dtype == torch.float32 and out.ndim == 2 and out.size(1) > 1:
                self.max_fp32_bytes = max(self.max_fp32_bytes, out.numel() * out.element_size())
            return out

    for n_rows in (1, 17, 64, 127, 128):
        w = torch.randn(n_rows, 64, dtype=torch.bfloat16)
        fp8_w = quantize_frozen_weight_fp8(w)
        expected = (fp8_w.w_fwd.float() * fp8_w.scale_fwd.t()).to(fp8_w.act_dtype).contiguous()
        tracker = _MaxFP32TempTracker()
        with tracker:
            got = dequantize_fp8_weight(fp8_w)
        assert torch.equal(got, expected)
        assert tracker.max_fp32_bytes <= cap_bytes, (
            f"dequantize_fp8_weight allocated {tracker.max_fp32_bytes}B fp32 temp > cap {cap_bytes}B for rows={n_rows}"
        )


def test_restore_fp8_tears_down_graph_controllers_and_frees_incrementally(monkeypatch):
    # Regression test (red on v3.3, green on v3.4):
    # on_train_end must reset graph/offloaders, drop controllers holding w_fwd, restore FP8 BEFORE
    # vision/embedding, and free each state's w_bwd before dequantizing + free prior states' FP8 incrementally.
    torch.manual_seed(403)

    class _ToyDecoderLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = _make_lora(64, 32)
            self.k_proj = _make_lora(64, 16)
            self.v_proj = _make_lora(64, 16)
            self.gate_proj = nn.Linear(64, 32, bias=False, dtype=torch.bfloat16)
            self.gate_proj.weight.requires_grad_(False)
            self.down_proj = _make_lora(64, 64)
            for m in (self.q_proj, self.k_proj, self.v_proj, self.down_proj):
                m.base_layer.lora_addmm_enabled = True

    class _ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([_ToyDecoderLayer(), _ToyDecoderLayer()])

    base_model = _ToyModel()
    fp8_states = []
    layer_tiers = []
    # Keep weakrefs ONLY so we can observe exact per-state release timing during _restore_fp8().
    state_refs: list[tuple[weakref.ref, weakref.ref]] = []
    with patch.object(LoraLinear, "forward", peft_lora_forward):
        for layer in base_model.layers:
            _pack_lora_projections(layer, _QKV_GATE_PROJECTIONS)
            st_packed = _quantize_packed_group_fp8(layer, _QKV_GATE_PROJECTIONS, use_fast_accum=False)
            st_single = _quantize_single_proj_fp8(layer, "down_proj", use_fast_accum=False)
            assert st_packed is not None and st_single is not None
            fp8_states.extend((st_packed, st_single))
            state_refs.append((weakref.ref(st_packed.fp8_weight.w_fwd), weakref.ref(st_packed.fp8_weight.w_bwd)))
            state_refs.append((weakref.ref(st_single.fp8_weight.w_fwd), weakref.ref(st_single.fp8_weight.w_bwd)))
            layer_tiers.append(((st_packed.fp8_weight.w_fwd,), (st_single.fp8_weight.w_fwd,), ()))
            del st_packed, st_single

    cb = _MuseGlimmerSelectiveRecompute(
        tuple(base_model.layers),
        layer_tiers,
        torch.device("cpu"),
        fp8_owner=base_model,
        fp8_states=fp8_states,
        plan=True,
    )
    del fp8_states, layer_tiers

    events: list[str] = []
    orig_reset = cb._graph_runner.reset
    orig_off_close = cb._offloader.close
    orig_toff_close = cb._tensor_offloader.close
    orig_restore_fp8 = cb._restore_fp8
    orig_restore_vis = cb._restore_vision
    orig_restore_emb = cb._restore_embedding

    cb._graph_runner.reset = lambda: (events.append("graph_reset"), orig_reset())[1]
    cb._offloader.close = lambda: (events.append("offloader_close"), orig_off_close())[1]
    cb._tensor_offloader.close = lambda: (events.append("tensor_offloader_close"), orig_toff_close())[1]
    cb._restore_fp8 = lambda: (events.append("restore_fp8"), orig_restore_fp8())[1]
    cb._restore_vision = lambda: (events.append("restore_vision"), orig_restore_vis())[1]
    cb._restore_embedding = lambda: (events.append("restore_embedding"), orig_restore_emb())[1]

    # Spy on dequantize helper inside muse_glimmer to verify incremental FP8 release DURING the loop.
    deq_attr = "dequantize_fp8_tensors" if hasattr(mg_mod, "dequantize_fp8_tensors") else "dequantize_fp8_weight"
    orig_deq = getattr(mg_mod, deq_attr)
    observed_dead_bwd: list[int] = []
    observed_dead_fwd: list[int] = []

    def spy_deq(*args, **kwargs):
        observed_dead_bwd.append(sum(1 for _, rb in state_refs if rb() is None))
        observed_dead_fwd.append(sum(1 for rf, _ in state_refs if rf() is None))
        return orig_deq(*args, **kwargs)

    monkeypatch.setattr(mg_mod, deq_attr, spy_deq)

    cb.on_train_end(None, None, None)
    gc.collect()

    # 1. Exact teardown order: graph & offloaders first, then restore_fp8, then vision & embedding.
    assert events.index("graph_reset") < events.index("restore_fp8")
    assert events.index("offloader_close") < events.index("restore_fp8")
    assert events.index("tensor_offloader_close") < events.index("restore_fp8")
    assert events.index("restore_fp8") < events.index("restore_vision")
    assert events.index("restore_fp8") < events.index("restore_embedding")

    # 2. Controllers must no longer pin any FP8 w_fwd references.
    assert cb._controller._layer_tiers == {False: (), True: ()}
    assert cb._long_controller._layer_tiers == {False: (), True: ()}

    # 3. Incremental release proved DURING the restore loop:
    #    - First dequant call already freed at least 1 w_bwd before allocating its BF16 tensor!
    #    - Later dequant calls saw prior states' w_fwd AND w_bwd already freed.
    assert observed_dead_bwd and observed_dead_bwd[0] >= 1, f"w_bwd not freed before dequant: {observed_dead_bwd}"
    assert observed_dead_fwd[-1] >= 3, f"Prior states' w_fwd stayed pinned during restore loop: {observed_dead_fwd}"
    assert observed_dead_bwd[-1] == len(state_refs), f"w_bwd not freed incrementally: {observed_dead_bwd}"

    # 4. After on_train_end, every FP8 tensor is dead and every weight is restored to BF16 cleanly.
    assert all(rf() is None and rb() is None for rf, rb in state_refs)
    for layer in base_model.layers:
        assert layer.q_proj.base_layer.weight.dtype == torch.bfloat16
        assert layer.gate_proj.weight.dtype == torch.bfloat16
        assert layer.down_proj.base_layer.weight.dtype == torch.bfloat16
        assert "forward" not in vars(layer.q_proj.base_layer)
        assert "forward" not in vars(layer.gate_proj)
        assert "forward" not in vars(layer.down_proj)
        assert "forward" not in vars(layer.down_proj.base_layer)


def test_decoder_graph_runner_drops_capture_frame_before_eager_fallback():
    # Regression test (red on v3.4, green on v3.5):
    # If _capture_fn raises, exc.__traceback__ MUST NOT pin failed capture tensors while eager fallback runs.
    torch.manual_seed(501)
    layers = (_ToyLayer(16), _ToyLayer(16))
    norm = nn.LayerNorm(16)
    pinned_ref: list[weakref.ref] = []
    fallback_saw_dead: list[bool] = []

    def failing_capture(run_stack, hidden_states, cos, sin, params, key, init_seed):
        captured_buf = torch.randn(32, 32)
        pinned_ref.append(weakref.ref(captured_buf))
        raise RuntimeError("simulated CUDA graph capture failure")

    runner = MuseGlimmerDecoderGraphRunner(capture_fn=failing_capture, min_eager_steps=0, require_cuda=False)

    def run_stack(h, c, s):
        if pinned_ref:
            fallback_saw_dead.append(pinned_ref[-1]() is None)
        for layer in layers:
            h = layer(h, c, s)
        return norm(h)

    x = torch.randn(1, 8, 16, requires_grad=True)
    cos, sin = torch.ones(1, 8, 16), torch.zeros(1, 8, 16)
    out = runner.run(layers, norm, run_stack, x, cos, sin)
    out.sum().backward()

    assert pinned_ref and fallback_saw_dead == [True], (
        "Failed capture frame/tensors were still pinned via exc.__traceback__ during eager fallback!"
    )
    assert runner._entry is None


def test_decoder_graph_runner_skips_capture_on_live_grads_and_low_headroom(monkeypatch):
    # Regression test (red on v3.4, green on v3.5):
    # 1. Never attempt side-stream graph capture when any param already has a live .grad (multi-chunk / GA).
    # 2. Never attempt capture when free + reclaimable VRAM is below min_free_bytes.
    # 3. _MuseGlimmerSelectiveRecompute.for_batch accepts allow_cuda_graph=False for multi-chunk row-split.
    torch.manual_seed(502)
    layers = (_ToyLayer(16), _ToyLayer(16))
    norm = nn.LayerNorm(16)
    capture_calls = 0

    def spy_capture(run_stack, hidden_states, cos, sin, params, key, init_seed):
        nonlocal capture_calls
        capture_calls += 1
        return _mock_capture(run_stack, hidden_states, cos, sin, params, key, init_seed)

    runner = MuseGlimmerDecoderGraphRunner(capture_fn=spy_capture, min_eager_steps=0, require_cuda=False)

    def run_stack(h, c, s):
        for layer in layers:
            h = layer(h, c, s)
        return norm(h)

    cos, sin = torch.ones(1, 8, 16), torch.zeros(1, 8, 16)
    # 1. Live p.grad from an earlier micro-chunk must prevent capture!
    first_param = next(layers[0].parameters())
    first_param.grad = torch.ones_like(first_param)
    x1 = torch.randn(1, 8, 16, requires_grad=True)
    runner.run(layers, norm, run_stack, x1, cos, sin).sum().backward()
    assert capture_calls == 0 and runner._entry is None

    # Clear grads, but simulate insufficient free+reclaimable GPU headroom -> must still skip capture!
    for p in (*layers[0].parameters(), *layers[1].parameters(), *norm.parameters()):
        p.grad = None
    assert hasattr(mg_graph_mod, "_has_capture_headroom")
    monkeypatch.setattr(mg_graph_mod, "_has_capture_headroom", lambda device, need: need <= 1024)
    x2 = torch.randn(1, 8, 16, requires_grad=True)
    runner.run(layers, norm, run_stack, x2, cos, sin, min_free_bytes=4096).sum().backward()
    assert capture_calls == 0 and runner._entry is None

    # Sufficient headroom + clean grads -> captures cleanly!
    for p in (*layers[0].parameters(), *layers[1].parameters(), *norm.parameters()):
        p.grad = None
    x3 = torch.randn(1, 8, 16, requires_grad=True)
    runner.run(layers, norm, run_stack, x3, cos, sin, min_free_bytes=512).sum().backward()
    assert capture_calls == 1 and runner._entry is not None

    # 3. Verify for_batch exposes allow_cuda_graph kwarg (used by _split_rows_loss on multi-chunk steps).
    sig = inspect.signature(_MuseGlimmerSelectiveRecompute.for_batch)
    assert "allow_cuda_graph" in sig.parameters and sig.parameters["allow_cuda_graph"].default is True


def test_dequantize_fp8_rejects_non_fp8_weight_no_inplace_mutation():
    # Regression test (red on v3.4, green on v3.5):
    # dequantize_fp8_tensors / fp8_linear_fallback must reject non-float8 w_fwd so .float().mul_()
    # can never alias and mutate a float32 weight tensor in place.
    torch.manual_seed(503)
    w_fp32 = torch.randn(16, 32, dtype=torch.float32)
    w_orig = w_fp32.clone()
    scale = torch.full((1, 16), 2.5, dtype=torch.float32)

    with pytest.raises(TypeError, match="float8"):
        dequantize_fp8_tensors(w_fp32, scale, torch.bfloat16)
    assert torch.equal(w_fp32, w_orig), "float32 weight was mutated in place!"

    w_bf16 = torch.randn(16, 32, dtype=torch.bfloat16)
    with pytest.raises(TypeError, match="float8"):
        dequantize_fp8_tensors(w_bf16, scale, torch.bfloat16)

    bad_fp8 = FP8FrozenWeight(
        w_fwd=w_fp32,
        scale_fwd=scale,
        w_bwd=w_fp32.t().contiguous(),
        scale_bwd=torch.ones((1, 32), dtype=torch.float32),
        act_dtype=torch.bfloat16,
    )
    x = torch.randn(1, 8, 32, dtype=torch.bfloat16, requires_grad=True)
    with pytest.raises(TypeError, match="float8"):
        fp8_linear_fallback(x, bad_fp8)
    assert torch.equal(w_fp32, w_orig)


def test_cuda_graph_skip_warnings_fire_once_per_reason_and_shape(caplog, monkeypatch):
    # Regression test (red on v3.5, green on v3.5.1):
    # Each CUDA graph skip reason (multi_chunk, live_grads, low_headroom) must log ONE warning
    # per (reason, shape) and never spam per step.
    torch.manual_seed(601)
    layers = (_ToyLayer(16), _ToyLayer(16))
    norm = nn.LayerNorm(16)
    runner = MuseGlimmerDecoderGraphRunner(capture_fn=_mock_capture, min_eager_steps=0, require_cuda=False)

    def run_stack(h, c, s):
        for layer in layers:
            h = layer(h, c, s)
        return norm(h)

    def _skip_records(reason: str) -> list[logging.LogRecord]:
        return [r for r in caplog.records if r.levelno == logging.WARNING and f"reason={reason}" in r.getMessage()]

    with caplog.at_level(logging.WARNING, logger="halo.models.families.muse_glimmer_graph"):
        # 1. live_grads: 3 repeats on shape A -> 1 warning; 2 repeats on shape B -> 2 warnings total.
        first_param = next(layers[0].parameters())
        first_param.grad = torch.ones_like(first_param)
        for seq in (8, 8, 8, 12, 12):
            cos, sin = torch.ones(1, seq, 16), torch.zeros(1, seq, 16)
            x = torch.randn(1, seq, 16, requires_grad=True)
            runner.run(layers, norm, run_stack, x, cos, sin).sum().backward()
        assert len(_skip_records("live_grads")) == 2
        assert "(1, 8, 16)" in _skip_records("live_grads")[0].getMessage()
        assert "(1, 12, 16)" in _skip_records("live_grads")[1].getMessage()

        # 2. low_headroom: 3 repeats on shape A -> 1 warning; 2 repeats on shape B -> 2 warnings total.
        monkeypatch.setattr(mg_graph_mod, "_has_capture_headroom", lambda device, need: False)
        for seq in (8, 8, 8, 12, 12):
            for p in (*layers[0].parameters(), *layers[1].parameters(), *norm.parameters()):
                p.grad = None
            cos, sin = torch.ones(1, seq, 16), torch.zeros(1, seq, 16)
            x = torch.randn(1, seq, 16, requires_grad=True)
            runner.run(layers, norm, run_stack, x, cos, sin, min_free_bytes=4096).sum().backward()
        assert len(_skip_records("low_headroom")) == 2

        # 3. multi_chunk via _MuseGlimmerSelectiveRecompute.for_batch(..., allow_cuda_graph=False).
        dummy_layer = nn.Linear(4, 4)
        dummy_layer.hidden_size = 4
        dummy_layer.input_layernorm = SimpleNamespace(weight=torch.zeros(4, dtype=torch.bfloat16))
        ctrl = SimpleNamespace(
            layer_policies_for_budget=lambda *_a, **_kw: {dummy_layer: mg_mod.SKIP_CHECKPOINT},
        )
        recompute = _MuseGlimmerSelectiveRecompute.__new__(_MuseGlimmerSelectiveRecompute)
        recompute._plan = True
        recompute._vision_hook = None
        recompute._park_vision = lambda: None
        recompute._selective_token_limit = 4096
        recompute._layers = (dummy_layer,)
        recompute._offloader = SimpleNamespace(prepare=lambda *_a, **_kw: None)
        recompute._offload_batch = None
        recompute._selective_installed = True
        recompute._device = torch.device("cpu")
        recompute._baselines = {((2, 8), 0): (0, 0), ((4, 8), 0): (0, 0)}
        recompute._warmup_until = 0
        recompute._stock_starts = {}
        recompute._available_budget = lambda *_a, **_kw: (1 << 30, 1 << 30)
        recompute._overshoot = {}
        recompute._packed_token_limit = 4096
        recompute._long_tier_tokens = 4096
        recompute._controller = ctrl
        recompute._long_controller = ctrl
        recompute._very_long_controller = ctrl
        recompute._unpacked_controller = ctrl
        recompute._layer_costs = (mg_mod.LayerMemoryCost(bytes_per_token=1024, fixed_bytes=0),)
        recompute._offload_min_tokens = 0
        recompute._plan_tensor_offload = lambda *_a, **_kw: (None, None, None, 0)
        recompute._logged_shapes = set()
        recompute._planned = {}
        recompute._selected = None
        recompute._tensor_offload_batch = None
        recompute._text_model = object()
        recompute._graph_runner = MuseGlimmerDecoderGraphRunner(require_cuda=False)
        recompute._fp8_states = ()

        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *_a, **_kw: 0)
        monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *_a, **_kw: 0)
        monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *_a, **_kw: 0)
        monkeypatch.setattr(mg_mod, "muse_glimmer_cuda_graphs", lambda: True)

        for shape in ((2, 8), (2, 8), (2, 8), (4, 8), (4, 8)):
            batch = {"input_ids": torch.zeros(shape, dtype=torch.long), "use_cache": False}
            with recompute.for_batch(batch, step=2, allow_cuda_graph=False):
                pass
        assert len(_skip_records("multi_chunk")) == 2
        assert "(2, 8)" in _skip_records("multi_chunk")[0].getMessage()
        assert "(4, 8)" in _skip_records("multi_chunk")[1].getMessage()


def _ref_per_doc_attention_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: list[int],
    *,
    scaling: float,
    causal: bool,
    sliding_window: int | None,
) -> torch.Tensor:
    n_q, n_kv = q.size(1), k.size(1)
    n_groups = n_q // n_kv
    outs = []
    for s, e in zip(cu_seqlens[:-1], cu_seqlens[1:], strict=True):
        qd = q[s:e].float().transpose(0, 1)  # [Hq, L, D]
        kd = k[s:e].float().transpose(0, 1).repeat_interleave(n_groups, dim=0)
        vd = v[s:e].float().transpose(0, 1).repeat_interleave(n_groups, dim=0)
        seq = e - s
        scores = torch.matmul(qd, kd.transpose(-2, -1)) * scaling
        pos = torch.arange(seq, device=q.device)
        diff = pos.unsqueeze(1) - pos.unsqueeze(0)
        mask = torch.ones((seq, seq), dtype=torch.bool, device=q.device)
        if causal:
            mask &= diff >= 0
        if sliding_window is not None:
            mask &= diff.abs() < sliding_window if not causal else diff < sliding_window
        scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        outs.append(torch.matmul(probs, vd).transpose(0, 1))
    return torch.cat(outs, dim=0)


def test_sm120_unaligned_multidoc_gqa_routes_to_per_doc_sdpa_with_once_warning(caplog, monkeypatch):
    # Regression test (red on v3.5, green on v3.5.1):
    # Unaligned (% 64 != 0) multi-doc varlen GQA and padded batch>1 GQA on SM120+ must route to
    # per-doc / masked SDPA (exact fwd+bwd parity, zero cross-doc leak, sliding-window aware,
    # never falling through into HF flash_attention_4) with a one-time warning per (reason, shape).
    torch.manual_seed(602)
    assert hasattr(mg_mod, "_run_per_doc_sdpa")
    assert hasattr(mg_mod, "_has_unaligned_multidoc_cu")
    mg_mod._warned_sm120_gqa_shapes.clear()

    # 1. Exact alignment predicate checks: 64-aligned and single-doc stay untouched.
    assert not mg_mod._has_unaligned_multidoc_cu(
        torch.tensor([0, 37], dtype=torch.int32), torch.tensor([0, 37], dtype=torch.int32)
    )
    assert not mg_mod._has_unaligned_multidoc_cu(
        torch.tensor([0, 64, 192], dtype=torch.int32), torch.tensor([0, 64, 192], dtype=torch.int32)
    )
    assert mg_mod._has_unaligned_multidoc_cu(
        torch.tensor([0, 17, 50, 99], dtype=torch.int32), torch.tensor([0, 17, 50, 99], dtype=torch.int32)
    )

    # 2. Forward & backward parity + zero cross-doc leakage for causal + sliding_window (doc_len > window).
    cu_list = [0, 17, 50, 99]
    cu = torch.tensor(cu_list, dtype=torch.int32)
    scaling = 16.0**-0.5
    for window in (None, 16):
        q = torch.randn(99, 8, 16, dtype=torch.float32, requires_grad=True)
        k = torch.randn(99, 2, 16, dtype=torch.float32, requires_grad=True)
        v = torch.randn(99, 2, 16, dtype=torch.float32, requires_grad=True)
        grad_out = torch.randn(99, 8, 16, dtype=torch.float32)

        out = mg_mod._run_per_doc_sdpa(q, k, v, cu, cu, scaling=scaling, causal=True, sliding_window=window)
        out.backward(grad_out)

        q_ref = q.detach().clone().requires_grad_(True)
        k_ref = k.detach().clone().requires_grad_(True)
        v_ref = v.detach().clone().requires_grad_(True)
        out_ref = _ref_per_doc_attention_fp32(
            q_ref, k_ref, v_ref, cu_list, scaling=scaling, causal=True, sliding_window=window
        )
        out_ref.backward(grad_out)

        assert torch.allclose(out.detach(), out_ref.detach(), atol=1e-5, rtol=1e-5)
        assert torch.allclose(q.grad, q_ref.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(k.grad, k_ref.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(v.grad, v_ref.grad, atol=1e-5, rtol=1e-5)

        # Cross-doc leak check: perturb doc 1 heavily -> doc 0 and doc 2 outputs must be bit-identical.
        k_pert = k.detach().clone()
        v_pert = v.detach().clone()
        k_pert[17:50] += 50.0
        v_pert[17:50] -= 50.0
        out_pert = mg_mod._run_per_doc_sdpa(
            q.detach(), k_pert, v_pert, cu, cu, scaling=scaling, causal=True, sliding_window=window
        )
        assert torch.equal(out_pert[:17], out.detach()[:17])
        assert torch.equal(out_pert[50:], out.detach()[50:])

    # 3. _attention_forward on mocked SM120+ with packed position_ids and padded batch>1 NEVER calls HF FA4.
    fa4_called = 0

    def forbidden_fa4(*_args, **_kwargs):
        nonlocal fa4_called
        fa4_called += 1
        raise AssertionError("SM120 unaligned GQA must NEVER fall through into HF flash_attention_4")

    class _FakeAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.head_dim = 16
            self.scaling = 16.0**-0.5
            self.sliding_window = 16
            self.is_causal = True
            self.attention_dropout = 0.0
            self.config = SimpleNamespace(_attn_implementation="flash_attention_4")
            self.qk_norm = lambda x: x
            self.qk_scale_factor = 1.0
            self.o_proj = nn.Linear(8 * 16, 8 * 16, bias=False)
            self.gate_proj = nn.Linear(8 * 16, 8 * 16, bias=False)

    attn = _FakeAttn()
    monkeypatch.setattr(mg_mod, "_is_sm120_plus", lambda _dev: True)
    monkeypatch.setattr(mg_mod, "_run_fa4_direct", lambda *_a, **_kw: None)
    monkeypatch.setattr(mg_mod.hf.ALL_ATTENTION_FUNCTIONS, "get_interface", lambda *_a, **_kw: forbidden_fa4)

    with caplog.at_level(logging.WARNING, logger="halo.models.families.muse_glimmer"):
        # 3a. Packed position_ids (3 unaligned docs: 17, 33, 49) -> routes to per-doc SDPA, warns once across 3 calls.
        pos_ids = torch.cat((torch.arange(17), torch.arange(33), torch.arange(49))).unsqueeze(0)
        h_pack = torch.randn(1, 99, 8 * 16, requires_grad=True)
        q_p = torch.randn(1, 99, 8 * 16, requires_grad=True)
        k_p = torch.randn(1, 99, 2 * 16, requires_grad=True)
        v_p = torch.randn(1, 99, 2 * 16, requires_grad=True)
        g_p = torch.randn(1, 99, 8 * 16, requires_grad=True)
        monkeypatch.setattr(mg_mod, "_packed_projection_outputs", lambda *_a, **_kw: (q_p, k_p, v_p, g_p))
        for _ in range(3):
            out_p, _ = mg_mod._attention_forward(
                attn, h_pack, position_embeddings=None, attention_mask=None, position_ids=pos_ids
            )
            assert torch.isfinite(out_p).all()
        out_p.sum().backward()
        assert torch.isfinite(q_p.grad).all() and torch.isfinite(k_p.grad).all() and torch.isfinite(v_p.grad).all()
        varlen_warns = [r for r in caplog.records if "reason=sm120_varlen_gqa_unaligned" in r.getMessage()]
        assert len(varlen_warns) == 1

        # 3b. Padded batch=2 (unaligned valid lengths 17 and 35) -> routes to guarded SDPA, warns once across 3 calls.
        mask_2d = torch.zeros(2, 48, dtype=torch.long)
        mask_2d[0, :17] = 1
        mask_2d[1, :35] = 1
        h_pad = torch.randn(2, 48, 8 * 16, requires_grad=True)
        q_b = torch.randn(2, 48, 8 * 16, requires_grad=True)
        k_b = torch.randn(2, 48, 2 * 16, requires_grad=True)
        v_b = torch.randn(2, 48, 2 * 16, requires_grad=True)
        g_b = torch.randn(2, 48, 8 * 16, requires_grad=True)
        monkeypatch.setattr(mg_mod, "_packed_projection_outputs", lambda *_a, **_kw: (q_b, k_b, v_b, g_b))
        for _ in range(3):
            out_b, _ = mg_mod._attention_forward(attn, h_pad, position_embeddings=None, attention_mask=mask_2d)
            assert torch.isfinite(out_b).all()
        out_b.sum().backward()
        assert torch.isfinite(q_b.grad).all() and torch.isfinite(k_b.grad).all() and torch.isfinite(v_b.grad).all()
        padded_warns = [r for r in caplog.records if "reason=sm120_padded_gqa_unaligned" in r.getMessage()]
        assert len(padded_warns) == 1
        assert fa4_called == 0


def test_load_time_triton_warmup_covers_philox_256_strided_gate_rope_and_adamw(monkeypatch):
    # Regression test (red on v3.5, green on v3.5.1):
    # Load-time warmups must cover rows>=256 (Philox), adapter param grads (dwa), strided+contiguous
    # gated_sigmoid, fused_weightless_rmsnorm_rope for both ROWS=4 (256) and ROWS=16 (512) even under
    # FP8, reachable Philox (BM/SPLIT_K/SPLIT_M/USE_SEED_PTR) specializations, and AdamWBF16 registration.
    assert hasattr(adamw_bf16_mod, "warm_adamw_bf16_kernels")
    assert adamw_bf16_mod.warm_adamw_bf16_kernels in kw_mod._warmups

    torch.manual_seed(603)

    class _ToyWarmAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.head_dim = 16
            self.qk_norm = SimpleNamespace(eps=1e-6)
            self.qk_scale_factor = 1.0
            self.q_proj = _make_lora(64, 32, rank=16, dropout=0.05)
            self.k_proj = _make_lora(64, 16, rank=16, dropout=0.05)
            self.v_proj = _make_lora(64, 16, rank=16, dropout=0.05)
            self.gate_proj = nn.Linear(64, 32, bias=False, dtype=torch.bfloat16)
            self.gate_proj.weight.requires_grad_(False)
            self.o_proj = _make_lora(32, 64, rank=16, dropout=0.05)
            for m in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
                m.base_layer.lora_addmm_enabled = True

    owner = _ToyWarmAttn()
    fp8_calls: list[dict] = []
    rope_calls: list[tuple[int, bool]] = []
    philox_warm_calls: list[set[tuple[int, int, int]]] = []

    def fake_fp8_lora_linear(
        x, fp8_w, adapters, *, split_outputs=False, frozen_tail_width=0, act_kind=None, act_gate=None
    ):
        fp8_calls.append(
            {
                "rows": x.shape[0] * x.shape[1],
                "act_kind": act_kind,
                "gate_is_contig": None if act_gate is None else act_gate.is_contiguous(),
            }
        )
        out_dim = fp8_w.w_fwd.size(0)
        # Keep gradient edge to x, act_gate, and adapter weights so autograd.grad succeeds cleanly.
        y = x.sum(dim=-1, keepdim=True).expand(*x.shape[:-1], out_dim) * 0.0
        if act_gate is not None:
            y = y + act_gate.sum(dim=-1, keepdim=True) * 0.0
        for mod, name in adapters:
            y = y + (mod.lora_A[name].weight.sum() + mod.lora_B[name].weight.sum()) * 0.0
        if split_outputs:
            widths = [mod.out_features for mod, _ in adapters]
            if frozen_tail_width:
                widths.append(frozen_tail_width)
            return torch.split(y, widths, dim=-1)
        return y

    def fake_norm_rope(q, k, cos, sin, eps, q_scale, k_scale=1.0, unsqueeze_dim=1):
        rope_calls.append((q.shape[0] * q.shape[1], cos is not None))
        return q * 1.0, k * 1.0

    monkeypatch.setattr(mg_mod, "fp8_lora_linear", fake_fp8_lora_linear)
    monkeypatch.setattr(mg_mod, "fused_weightless_rmsnorm_rope", fake_norm_rope)
    monkeypatch.setattr(mg_mod, "_supports_fa4_direct", lambda _owner: True)
    monkeypatch.setattr(mg_mod, "supports_philox_lora", lambda rows, *_a, **_kw: rows >= 256)
    monkeypatch.setattr(
        mg_mod, "_warm_philox_lora_specializations", lambda _dev, _dt, specs: philox_warm_calls.append(set(specs))
    )

    with patch.object(LoraLinear, "forward", peft_lora_forward):
        _pack_lora_projections(owner, _QKV_GATE_PROJECTIONS)
        packed_st = _quantize_packed_group_fp8(owner, _QKV_GATE_PROJECTIONS, use_fast_accum=False)
        o_st = _quantize_single_proj_fp8(owner, "o_proj", use_fast_accum=False)
        assert packed_st is not None and o_st is not None
        try:
            mg_mod._warm_packed_muse_glimmer_ops(
                [(owner, _QKV_GATE_PROJECTIONS)],
                torch.device("cpu"),
                fp8_states=(packed_st, o_st),
            )
        finally:
            _restore_fp8_state(o_st)
            _restore_fp8_state(packed_st)

    # 1. Every fp8_lora_linear warmup call used rows >= 256 (eligible for Philox!).
    assert fp8_calls and all(c["rows"] >= 256 for c in fp8_calls), f"Warmup used rows < 256: {fp8_calls}"
    # 2. o_proj warmed BOTH strided (False) AND contiguous (True) gated_sigmoid act_gate!
    gate_contigs = {c["gate_is_contig"] for c in fp8_calls if c["act_kind"] == "gated_sigmoid"}
    assert gate_contigs == {False, True}, f"Expected both strided and contiguous gate warmups, got {gate_contigs}"
    # 3. fused_weightless_rmsnorm_rope warmed BOTH ROWS=4 (256) AND ROWS=16 (512), both NoPE and RoPE!
    assert (256, False) in rope_calls and (256, True) in rope_calls, f"Missing 256 norm_rope calls: {rope_calls}"
    assert (512, False) in rope_calls and (512, True) in rope_calls, f"Missing 512 norm_rope calls: {rope_calls}"
    # 4. _warm_philox_lora_specializations received both packed (G=3) and single (G=1) specs!
    assert philox_warm_calls and (3, 16, 64) in philox_warm_calls[0] and (1, 16, 32) in philox_warm_calls[0]


def test_fa4_saved_fwd_abi_mismatch_warns_once_and_returns_false(caplog, monkeypatch):
    # Regression test (red on v3.5, green on v3.5.1):
    # supports_fa4_saved_fwd must log ONE warning on b37 ABI mismatch at either flash_attn_func
    # or flash_attn_varlen_func and return False (never silently downgrade).
    assert hasattr(fa4_ep_mod, "_warned_abi_mismatch")
    fa4_ep_mod._warned_abi_mismatch.clear()
    fa4_ep_mod.supports_fa4_saved_fwd.cache_clear()

    def _install_fake_cute(*, fail_dense: bool):
        iface = types.ModuleType("flash_attn.cute.interface")

        def _inner_fwd(q, _k, _v, *, b37: bool):
            out = torch.zeros_like(q)
            lse = torch.zeros((q.shape[0], q.shape[1]), dtype=torch.float32)
            return (out, lse, None, None, None) if b37 else (out, lse, "extra")

        iface._flash_attn_fwd = _inner_fwd
        cute = types.ModuleType("flash_attn.cute")
        cute.interface = iface

        def _dense(q, k, v, **_kw):
            res = iface._flash_attn_fwd(q, k, v, b37=not fail_dense)
            return res[0], res[1]

        def _varlen(q, k, v, **_kw):
            res = iface._flash_attn_fwd(q, k, v, b37=False)
            return res[0], res[1]

        cute.flash_attn_func = _dense
        cute.flash_attn_varlen_func = _varlen
        pkg = types.ModuleType("flash_attn")
        pkg.cute = cute
        monkeypatch.setitem(sys.modules, "flash_attn", pkg)
        monkeypatch.setitem(sys.modules, "flash_attn.cute", cute)
        monkeypatch.setitem(sys.modules, "flash_attn.cute.interface", iface)

    dev = torch.device("cpu")
    try:
        with caplog.at_level(logging.WARNING, logger="halo.models.attention.fa4_entry_points"):
            # 1. Dense flash_attn_func ABI mismatch -> returns False, warns exactly once even across cache clears.
            _install_fake_cute(fail_dense=True)
            for _ in range(3):
                fa4_ep_mod.supports_fa4_saved_fwd.cache_clear()
                assert (
                    fa4_ep_mod.supports_fa4_saved_fwd(dev, torch.bfloat16, heads=4, kv_heads=2, head_dim=16) is False
                )
            dense_warns = [
                r
                for r in caplog.records
                if r.levelno == logging.WARNING
                and "reason=fa4_b37_abi_mismatch" in r.getMessage()
                and "entry=flash_attn_func" in r.getMessage()
            ]
            assert len(dense_warns) == 1

            # 2. Varlen flash_attn_varlen_func ABI mismatch -> returns False, warns exactly once.
            _install_fake_cute(fail_dense=False)
            for _ in range(3):
                fa4_ep_mod.supports_fa4_saved_fwd.cache_clear()
                assert (
                    fa4_ep_mod.supports_fa4_saved_fwd(dev, torch.bfloat16, heads=4, kv_heads=2, head_dim=16) is False
                )
            varlen_warns = [
                r
                for r in caplog.records
                if r.levelno == logging.WARNING
                and "reason=fa4_b37_abi_mismatch" in r.getMessage()
                and "entry=flash_attn_varlen_func" in r.getMessage()
            ]
            assert len(varlen_warns) == 1
    finally:
        fa4_ep_mod.supports_fa4_saved_fwd.cache_clear()
        fa4_ep_mod._warned_abi_mismatch.clear()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
