"""Decoder-op parity on one CUDA device, including the release's norm and MLP widths."""

import copy
import os
from functools import partial
from types import MethodType
from unittest.mock import patch

import torch
import torch.nn.functional as F
import triton
from peft import LoraConfig
from peft.tuners.lora.layer import Linear as LoraLinear
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop
from transformers import MuseGlimmerConfig, MuseGlimmerTextConfig
from transformers.models.muse_glimmer import modeling_muse_glimmer as hf

from halo.kernels import lora_addmm
from halo.kernels.centered_rmsnorm import fused_centered_rmsnorm, fused_weightless_rmsnorm
from halo.kernels.fused_rope import fused_weightless_rmsnorm_rope
from halo.kernels.fused_softcap_ce import fused_chunked_softcap_cross_entropy
from halo.kernels.gated_sigmoid import fused_gated_sigmoid
from halo.kernels.rounded_swiglu import rounded_swiglu, rounded_swiglu_packed
from halo.model_loading.model_preparation import apply_family_patches
from halo.models.activation_offload import BoundaryOffloader, TensorOffloader
from halo.models.attention.fa4_entry_points import fa4_varlen_fwd, replay_fa4_fwd, supports_fa4_saved_fwd
from halo.models.families import muse_glimmer
from halo.models.kernel_warmups import warm_registered_kernels
from halo.models.selective_recompute import (
    SKIP_CHECKPOINT,
    build_frozen_mm_policy,
    install_layer_selective_recompute,
    install_selective_recompute,
)
from tests.common.harness import gpu_test_main
from tests.common.models import (
    TINY_MUSE_GLIMMER_TEXT_CONFIG,
    TINY_MUSE_GLIMMER_VISION_CONFIG,
    TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
)


def _norm_checks(stock_forward, device):
    width = 6656
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for eps in (1e-5, 1e-8):
            norm = hf.MuseGlimmerTextCenteredRMSNorm(width, eps).to(device=device, dtype=dtype)
            with torch.no_grad():
                norm.weight.fill_(0.25)
            for trainable in (False, True):
                norm.weight.requires_grad_(trainable)
                # Signed pairs isolate cast order from FP32 summation order.
                data = torch.ones((4, width + 4), device=device, dtype=dtype)[:, 1 : width + 1]
                data[:, 1::2] = -1
                x = data.requires_grad_()
                inputs = (x, norm.weight) if trainable else (x,)
                grad = torch.ones_like(x)
                expected, actual = stock_forward(norm, x), norm(x)
                assert "CenteredRMSNormBackward" in type(actual.grad_fn).__name__
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                torch.testing.assert_close(
                    torch.autograd.grad(actual, inputs, grad),
                    torch.autograd.grad(expected, inputs, grad),
                    atol=0,
                    rtol=0,
                )
                x = torch.randn_like(x).requires_grad_()
                inputs = (x, norm.weight) if trainable else (x,)
                grad = torch.randn_like(x)
                expected = stock_forward(norm, x)
                actual = fused_centered_rmsnorm(x, norm.weight, eps)
                # The two FP32 reduction trees can put a low-precision result on opposite sides of a cast tie.
                rtol = max(2e-6, torch.finfo(dtype).eps)
                torch.testing.assert_close(actual, expected, atol=2e-6, rtol=rtol)
                torch.testing.assert_close(
                    torch.autograd.grad(actual, inputs, grad),
                    torch.autograd.grad(expected, inputs, grad),
                    atol=4e-6,
                    rtol=rtol,
                )
    x = torch.ones((2, width), device=device, dtype=torch.bfloat16)
    x[0, 11] = float("nan")
    out = fused_centered_rmsnorm(x.requires_grad_(), torch.zeros_like(x[0]), 1e-8)
    assert out[0].isnan().all() and out[1].isfinite().all()
    assert torch.autograd.grad(out, x, torch.ones_like(x))[0][0].isnan().all()


def _mlp_checks(layer, stock_forward, device):
    for dtype in (torch.bfloat16, torch.float16):
        layer.to(device=device, dtype=dtype)
        warm_registered_kernels(layer)
        mlp = layer.mlp
        x = torch.randn((2, 13, mlp.hidden_size), device=device, dtype=dtype).requires_grad_()
        visited = []
        with mlp.down_proj.register_forward_pre_hook(lambda _, args: visited.append(type(args[0].grad_fn).__name__)):
            actual = mlp(x)
        assert visited == ["_FusedGLUBackward"]
        expected = stock_forward(mlp, x)
        grad = torch.randn_like(expected)
        inputs = (x, *mlp.parameters())
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(
            torch.autograd.grad(actual, inputs, grad),
            torch.autograd.grad(expected, inputs, grad),
            atol=0,
            rtol=0,
        )


def _lora_checks(projection, stock_forward, device, adapter_dtype):
    projection.bfloat16().requires_grad_(False)
    lora = LoraLinear(
        projection, "default", LoraConfig(lora_dropout=0.05, init_lora_weights=False), r=64, lora_alpha=96
    )
    lora.lora_A.to(dtype=adapter_dtype)
    lora.lora_B.to(dtype=adapter_dtype)
    stock = copy.deepcopy(lora)
    stock.forward = MethodType(stock_forward, stock)
    x = torch.randn((1, 17, projection.in_features), device=device, dtype=torch.bfloat16)
    receipts = []
    for module in (stock, lora):
        torch.cuda.manual_seed(51)
        leaf = x.detach().requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = checkpoint(module, leaf, use_reentrant=False)
        output.sum().backward()
        assert module.base_layer.weight.grad is None and module.lora_B.default.weight.grad.count_nonzero()
        receipts.append(
            (
                output,
                leaf.grad,
                module.lora_A.default.weight.grad,
                module.lora_B.default.weight.grad,
                torch.cuda.get_rng_state(device),
            )
        )
    expected, actual = receipts
    torch.testing.assert_close(actual[-1], expected[-1], atol=0, rtol=0)
    # Matching BF16 dtypes move rounding across both GEMMs and the residual add.
    eps = torch.finfo(torch.bfloat16).eps if adapter_dtype == torch.bfloat16 else 0.0
    for result, reference in zip(actual[:-1], expected[:-1], strict=True):
        torch.testing.assert_close(result, reference, rtol=eps, atol=2 * eps * reference.abs().max().item())


def _packed_norm_checks(device):
    dtype = torch.bfloat16
    width = 128
    lengths = (32 * width, 2 * width, 2 * width)
    packed = torch.randn((2, 17, sum(lengths)), device=device, dtype=dtype)
    norm = hf.MuseGlimmerRMSNorm(eps=1e-6, with_scale=False)
    for columns, scale in zip(packed.split(lengths, dim=-1)[:2], (3.87, 1.0), strict=True):
        x = columns.view(2, 17, -1, width).requires_grad_()
        assert not x.is_contiguous()
        output = fused_weightless_rmsnorm(x, norm.eps, scale)
        assert type(output.grad_fn).__name__ == "_WeightlessRMSNormBackward"
        saved, _ = output.grad_fn.saved_tensors
        assert saved.data_ptr() == x.data_ptr() and saved.stride() == x.stride()
        expected = norm(x) * scale
        dy = torch.randn_like(output)
        eps = torch.finfo(dtype).eps
        torch.testing.assert_close(output, expected, atol=2e-5, rtol=eps)
        torch.testing.assert_close(
            torch.autograd.grad(output, x, dy), torch.autograd.grad(expected, x, dy), atol=2e-5, rtol=eps
        )


def _packed_norm_rope_checks(device):
    dtype = torch.bfloat16
    width, q_heads, k_heads, seq = 128, 32, 2, 17
    lengths = (q_heads * width, k_heads * width, k_heads * width)
    packed = torch.randn((2, seq, sum(lengths)), device=device, dtype=dtype)
    norm = hf.MuseGlimmerRMSNorm(eps=1e-5, with_scale=False)
    tol = torch.finfo(dtype).eps
    for rotary, table_dtype, q_grad, k_grad in (
        (0, dtype, True, True),
        (128, dtype, True, True),
        (96, dtype, True, False),
        (96, torch.float32, False, True),
    ):
        cos, sin = (
            (torch.randn((1, seq, 2 * rotary), device=device, dtype=table_dtype)[..., ::2] for _ in range(2))
            if rotary
            else (None, None)
        )
        q = packed[..., : lengths[0]].view(2, seq, q_heads, width).requires_grad_(q_grad)
        k = packed[..., lengths[0] : lengths[0] + lengths[1]].view(2, seq, k_heads, width).requires_grad_(k_grad)
        assert not q.is_contiguous() and not k.is_contiguous()
        actual = fused_weightless_rmsnorm_rope(q, k, cos, sin, norm.eps, 3.87, 1.0, unsqueeze_dim=2)
        assert type(actual[0].grad_fn).__name__ == "_WeightlessNormRopeBackward"
        assert all(t.is_contiguous() for t in actual)

        expected = []
        for x, scale in ((q, 3.87), (k, 1.0)):
            y = norm(x) * scale
            if rotary:
                cropped, tail = y.split((rotary, width - rotary), dim=-1)
                first, second = cropped.chunk(2, dim=-1)
                rotated = torch.cat((-second, first), dim=-1)
                y = torch.cat((cropped * cos.unsqueeze(2) + rotated * sin.unsqueeze(2), tail), dim=-1)
            expected.append(y)
        torch.testing.assert_close(actual, tuple(expected), atol=2e-5, rtol=tol)

        active = tuple(i for i, req in enumerate((q_grad, k_grad)) if req)
        inputs = tuple((q, k)[i] for i in active)
        deltas = tuple(torch.randn_like(actual[i]) for i in active)
        grad_outputs = deltas if q_grad and k_grad else tuple(torch._neg_view(dy) for dy in deltas)
        torch.testing.assert_close(
            torch.autograd.grad(tuple(actual[i] for i in active), inputs, grad_outputs),
            torch.autograd.grad(
                tuple(expected[i] for i in active), inputs, tuple(dy.resolve_neg() for dy in grad_outputs)
            ),
            atol=2e-5,
            rtol=tol,
        )


def _frozen_head_ce_checks(device):
    weight = torch.eye(7, device=device, dtype=torch.bfloat16)
    hidden = torch.zeros((2, 7), device=device, dtype=weight.dtype, requires_grad=True)
    targets = torch.tensor([0, -100, 1, -100], device=device)[::2]
    scale, cap = 0.19611613513818404, 20.0
    for divisor, upstream, unit_grad_out in (
        (None, 1.0, True),
        (13, 1.0, True),
        (None, 0.003137, False),
        (13, -7.375, False),
    ):
        reduction = "mean" if divisor is None else "sum"
        logits = (F.linear(hidden, weight) * scale / cap).tanh() * cap
        expected = F.cross_entropy(logits.float(), targets, reduction=reduction)
        if divisor is not None:
            expected = expected / divisor
        loss = fused_chunked_softcap_cross_entropy(
            hidden,
            weight,
            targets,
            softcap=cap,
            reduction=reduction,
            num_items_in_batch=divisor,
            logit_scale=scale,
            unit_grad_out=unit_grad_out,
        )
        if unit_grad_out:
            assert type(loss.grad_fn).__name__ == "_FusedSinglePassSoftcapCEBackward"
        torch.testing.assert_close(loss, expected)
        grad_out = torch.full_like(loss, upstream)
        torch.testing.assert_close(
            torch.autograd.grad(loss, hidden, grad_out),
            torch.autograd.grad(expected, hidden, grad_out),
            atol=0,
            rtol=0,
        )


def _gated_sigmoid_rounding_check(device):
    x = torch.ones((2, 17), device=device, dtype=torch.bfloat16, requires_grad=True)
    gate = torch.full_like(x, -3.5, requires_grad=True)
    actual = fused_gated_sigmoid(x, gate)
    assert type(actual.grad_fn).__name__ == "_GatedSigmoidBackward"
    expected = x * gate.sigmoid()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    dy = torch.ones_like(x)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (x, gate), dy), torch.autograd.grad(expected, (x, gate), dy), atol=0, rtol=0
    )
    # Every finite BF16 gate first: a mismatch here is the kernel's sigmoid against ATen's, not a gradient's rounding.
    bits = torch.arange(-(2**15), 2**15, device=device, dtype=torch.int32).to(torch.int16)
    every_gate = bits.view(torch.bfloat16)
    every_gate = every_gate[every_gate.isfinite()].view(1, -1)
    ones = torch.ones_like(every_gate)
    torch.testing.assert_close(
        fused_gated_sigmoid(ones, every_gate), ones * every_gate.sigmoid(), atol=0, rtol=0, msg="forward sigmoid"
    )
    # Random rows separate ATen's CUDA sigmoid_backward, a * (1 - b) * b rounding after each step in the tensor's dtype,
    # from a single rounding of the fp32 product (its CPU kernel's order; at gate -3.5 above they differ by one ULP).
    generator = torch.Generator(device=device).manual_seed(0)
    x = (torch.randn((64, 1031), device=device, generator=generator) * 2).bfloat16().requires_grad_()
    gate = (torch.randn((64, 1031), device=device, generator=generator) * 4).bfloat16().requires_grad_()
    dy = torch.randn((64, 1031), device=device, generator=generator).bfloat16()
    actual, expected = fused_gated_sigmoid(x, gate), x * gate.sigmoid()
    torch.testing.assert_close(
        torch.autograd.grad(actual, (x, gate), dy), torch.autograd.grad(expected, (x, gate), dy), atol=0, rtol=0
    )


def _rounded_swiglu_checks(device):
    """The kernel against the eager ``silu(gate) * up``, which rounds SiLU to the projection dtype, bit for bit, in
    forward and backward over random rows, a single row, a ragged row count and a width past the one-tile launch."""
    generator = torch.Generator(device=device).manual_seed(7)
    for dtype in (torch.bfloat16, torch.float16):
        for rows, width in ((1, 64), (37, 1031), (5, 2048)):
            gate = (torch.randn((rows, width), device=device, generator=generator) * 3).to(dtype).requires_grad_()
            up = torch.randn((rows, width), device=device, generator=generator).to(dtype).requires_grad_()
            dy = torch.randn((rows, width), device=device, generator=generator).to(dtype)
            packed = torch.cat([gate.detach(), up.detach()], dim=-1).requires_grad_()
            expected = F.silu(gate) * up
            actual = rounded_swiglu(gate, up)
            assert type(actual.grad_fn).__name__ == "_FusedGLUBackward"
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            expected_grads = torch.autograd.grad(expected, (gate, up), dy)
            torch.testing.assert_close(
                torch.autograd.grad(actual, (gate, up), dy),
                expected_grads,
                atol=0,
                rtol=0,
            )
            actual = rounded_swiglu_packed(packed)
            assert type(actual.grad_fn).__name__ == "_FusedPackedGLUBackward"
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            expected_grad = torch.cat(expected_grads, dim=-1)
            torch.testing.assert_close(torch.autograd.grad(actual, packed, dy)[0], expected_grad, atol=0, rtol=0)


def _packed_glu_retained_checks(device):
    rows = torch.randn((4, 256), device=device, dtype=torch.bfloat16, requires_grad=True)
    before = rows.detach().clone()
    actual = rounded_swiglu_packed(rows)
    gate, up = rows.chunk(2, dim=-1)
    expected = torch.nn.functional.silu(gate) * up
    assert type(actual.grad_fn).__name__ == "_FusedPackedGLUBackward"
    for retain in (True, False):
        dy = torch.randn_like(expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, rows, dy, retain_graph=retain),
            torch.autograd.grad(expected, rows, dy, retain_graph=retain),
            atol=0,
            rtol=0,
        )
        torch.testing.assert_close(rows, before, atol=0, rtol=0)


def _packed_lora_warmup_and_frozen_h_checks(layer, device):
    layer.to(dtype=torch.bfloat16)
    groups = ((layer.self_attn, ("q_proj", "k_proj", "v_proj")), (layer.mlp, ("gate_proj", "up_proj")))
    for owner, names in groups:
        for name in names:
            base = getattr(owner, name).requires_grad_(False)
            adapter = LoraLinear(
                base, "default", LoraConfig(lora_dropout=0.25, init_lora_weights=False), r=8, lora_alpha=12
            ).bfloat16()
            adapter.lora_A.requires_grad_(False)
            setattr(owner, name, adapter)
        assert muse_glimmer._pack_lora_projections(owner, names) is not None
    host_rng, device_rng = torch.random.get_rng_state(), torch.cuda.get_rng_state(device)
    muse_glimmer._warm_packed_muse_glimmer_ops(groups, device)
    assert torch.equal(torch.random.get_rng_state(), host_rng)
    assert torch.equal(torch.cuda.get_rng_state(device), device_rng)

    owner, names = groups[1]
    modules = tuple(getattr(owner, name) for name in names)
    params = tuple(module.lora_B.default.weight for module in modules)
    x = torch.randn((1, 7, owner.hidden_size), device=device, dtype=torch.bfloat16)
    for autocast in (False, True):
        torch.cuda.manual_seed(14)
        with torch.autocast("cuda", enabled=autocast, dtype=x.dtype):
            expected = torch.cat(tuple(module(x) for module in modules), dim=-1)
        torch.cuda.manual_seed(14)
        with torch.autocast("cuda", enabled=autocast, dtype=x.dtype):
            actual = muse_glimmer._packed_projection_outputs(owner, names, x, split_outputs=False)
        assert type(actual.grad_fn).__name__ == "_PackedLoRALinearWithHBackward"
        dy = torch.ones_like(actual)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, params, dy), torch.autograd.grad(expected, params, dy))


def _layer_bypass_warmup_check(device):
    config = MuseGlimmerTextConfig(**{**TINY_MUSE_GLIMMER_TEXT_CONFIG, "head_dim": 128})
    major = torch.cuda.get_device_capability(device)[0]
    has_fa4 = major in (10, 12) and muse_glimmer._load_fa4() is not None
    config._attn_implementation = "flash_attention_4" if has_fa4 else "sdpa"
    # SM 12.0 FA4 backward rejects deterministic=True; seq=17 fits in one tile so dQ/dK/dV stay bitwise exact.
    attn_kwargs = {"deterministic": True} if (not has_fa4 or major == 10) else {}
    for dropout_p in (0.0, 0.05):
        layers = torch.nn.ModuleList(hf.MuseGlimmerTextDecoderLayer(config, i) for i in (0, 3))
        layers.to(device=device, dtype=torch.bfloat16).requires_grad_(False)
        adapter = LoraConfig(lora_dropout=dropout_p, init_lora_weights=False)
        groups, checkpoint_calls = [], []

        def recorded_checkpoint(function, *args, **kwargs):
            checkpoint_calls.append(True)
            return checkpoint(function, *args, **kwargs)

        for layer in layers:
            packed_by_owner = []
            for owner, names in (
                (layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
                (layer.mlp, ("gate_proj", "up_proj", "down_proj")),
            ):
                for name in names:
                    lora = LoraLinear(getattr(owner, name), "default", adapter, r=8, lora_alpha=16).bfloat16()
                    setattr(owner, name, lora)
                packed = names[:-1]
                packed_weight = muse_glimmer._pack_lora_projections(owner, packed)
                assert packed_weight is not None
                packed_by_owner.append(packed_weight)
                groups.append((owner, packed))
            assert muse_glimmer._full_layer_memory_cost(layer, packed_by_owner[0], packed_by_owner[1]) is not None
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = partial(recorded_checkpoint, use_reentrant=False)

        warm_registered_kernels(layers)
        muse_glimmer._warm_packed_muse_glimmer_ops(groups, device)
        seq = 17
        x = torch.randn((1, seq, config.hidden_size), device=device, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn((1, seq, 2 * config.hidden_size), device=device, dtype=x.dtype)[..., ::2]
        theta = torch.randn((1, seq, config.head_dim), device=device, dtype=x.dtype)
        rope = theta.cos(), theta.sin()
        inputs = (x, *(p for p in layers.parameters() if p.requires_grad))

        def run():
            torch.cuda.manual_seed(17)
            hidden = x
            for layer, positions in zip(layers, (rope, None), strict=True):
                hidden = layer(hidden, position_embeddings=positions, **attn_kwargs)
            return (hidden, *torch.autograd.grad(hidden, inputs, dy)), torch.cuda.get_rng_state(device)

        run()
        expected, expected_rng = run()
        assert len(checkpoint_calls) == 4
        checkpoint_calls.clear()
        assert (
            install_layer_selective_recompute(
                layers, lambda _layer, tokens: SKIP_CHECKPOINT if tokens == seq else None
            )
            == 2
        )
        compiled = []

        def record_compile(*, fn, **_):
            compiled.append(fn.name)
            return False

        with patch.object(triton.knobs.runtime, "jit_cache_hook", record_compile):
            actual, actual_rng = run()
        assert not checkpoint_calls
        assert not compiled, f"Layer bypass compiled Triton kernels {compiled!r} after two checkpointed passes"
        assert [t.stride() for t in actual] == [t.stride() for t in expected]
        torch.testing.assert_close(
            tuple(t.contiguous().view(torch.int16) for t in actual),
            tuple(t.contiguous().view(torch.int16) for t in expected),
            atol=0,
            rtol=0,
        )
        assert torch.equal(actual_rng, expected_rng)


def _offload_graph_checks(device):
    settings = {
        "HALO_MUSE_GLIMMER_OFFLOAD_MIN_TOKENS": "1",
        "HALO_MUSE_GLIMMER_OFFLOAD_SHORT_KEEP_LAYERS": "0",
        "HALO_MUSE_GLIMMER_OFFLOAD_HOST_RESERVE_MIB": "0",
    }
    with patch.dict(os.environ, settings):
        offloader = BoundaryOffloader(device)

    def step(x):
        return x.square().sin()

    def forward(x):
        batch = offloader.prepare(x.size(1), x.size(2), x.dtype, 2)
        assert batch is not None
        try:
            with batch.hooks():
                middle = checkpoint(step, x, use_reentrant=False)
            with batch.hooks():
                output = checkpoint(step, middle, use_reentrant=False)
            return middle, output
        finally:
            batch.close()

    seen = []
    offload = offloader.offload

    def record(slot, x, previous):
        seen.append(slot.buffer.data_ptr())
        return offload(slot, x, previous)

    x1, x2 = (torch.randn(1, 7, 16, device=device, requires_grad=True) for _ in range(2))
    with patch.object(offloader, "offload", record):
        middle, out1 = forward(x1)
        _, out2 = forward(x2)
    assert len(seen) == len(set(seen)) == 4

    def interrupt(_grad):
        raise RuntimeError("interrupt offloaded backward")

    with middle.register_hook(interrupt):
        try:
            torch.autograd.grad(out1.sum(), x1, retain_graph=True)
        except RuntimeError as error:
            assert str(error) == "interrupt offloaded backward"
        else:
            raise AssertionError("backward did not reach the interruption")

    offloader.close()
    for x, output in ((x1, out1), (x2, out2)):
        expected = torch.autograd.grad(step(step(x)).sum(), x)
        for retain in (True, False):
            actual = torch.autograd.grad(output.sum(), x, retain_graph=retain)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def _fa4_replay_checks(device):
    from flash_attn import cute  # noqa: PLC0415 — only B200/B300 runs this check

    dtype = torch.bfloat16
    heads, kv_heads, dim, seq = 8, 2, 128, 128
    assert supports_fa4_saved_fwd(device, dtype, heads=heads, kv_heads=kv_heads, head_dim=dim)
    for varlen in (False, True):
        prefix = (seq,) if varlen else (1, seq)
        inputs = tuple(
            torch.randn((*prefix, h, dim), device=device, dtype=dtype, requires_grad=True)
            for h in (heads, kv_heads, kv_heads)
        )
        before = inputs[0].detach().clone()
        flash = cute.flash_attn_varlen_func if varlen else cute.flash_attn_func
        cu = torch.tensor([0, 56, seq], device=device, dtype=torch.int32) if varlen else None
        max_len = 72 if varlen else seq
        det = torch.cuda.get_device_capability(device)[0] == 10
        opts = {"causal": True, "return_lse": True, "softmax_scale": dim**-0.5, "deterministic": det}
        if varlen:
            opts.update(cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=max_len, max_seqlen_k=max_len)
        expected, _ = flash(*inputs, **opts)
        with torch.no_grad():
            out, lse, verified = fa4_varlen_fwd(*inputs, cu, cu, max_len, max_len, dim**-0.5, True, det, layer_id=3)
        assert verified
        with replay_fa4_fwd(out, lse):
            actual, _ = flash(*inputs, **opts)
        assert actual.data_ptr() == out.data_ptr() and actual.data_ptr() != inputs[0].data_ptr()
        torch.testing.assert_close(inputs[0], before, atol=0, rtol=0)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        dy = torch.randn_like(expected)
        tol = 0 if det else 1e-2
        torch.testing.assert_close(
            torch.autograd.grad(actual, inputs, dy), torch.autograd.grad(expected, inputs, dy), atol=tol, rtol=tol
        )


def _train_saved_lora_layer(layer, save_output, x, cos, sin, dys):
    with patch.dict(os.environ, {"HALO_MUSE_GLIMMER_SAVE_LORA_OUTPUT": "1" if save_output else "0"}):
        qkv = muse_glimmer._pack_lora_projections(layer.self_attn, ("q_proj", "k_proj", "v_proj"))
        gate_up = muse_glimmer._pack_lora_projections(layer.mlp, ("gate_proj", "up_proj"))
    assert qkv is not None and gate_up is not None
    policy = build_frozen_mm_policy((qkv, gate_up))
    assert install_selective_recompute((layer,), lambda _tokens: policy) == 1
    params = [p for p in layer.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-3)
    adds = []
    apply_slices = lora_addmm._apply_lora_b_slices

    def count_adds(base_out, *args, **kwargs):
        adds.append(base_out.size(-1))
        return apply_slices(base_out, *args, **kwargs)

    losses, grads = [], []
    with (
        patch.object(lora_addmm, "_apply_lora_b_slices", count_adds),
        patch.object(
            lora_addmm._PackedLoRALinearWithH, "apply", wraps=lora_addmm._PackedLoRALinearWithH.apply
        ) as with_h,
        patch.object(
            lora_addmm._PackedLoRALinearPhilox, "apply", wraps=lora_addmm._PackedLoRALinearPhilox.apply
        ) as with_philox,
    ):
        for step, dy in enumerate(dys):
            torch.cuda.manual_seed(200 + step)
            with set_checkpoint_early_stop(False):
                out = layer(x, position_embeddings=(cos, sin))
                loss = (out.float() * dy.float()).sum()
                step_grads = torch.autograd.grad(loss, (x, *params))
            for param, grad in zip(params, step_grads[1:], strict=True):
                param.grad = grad
            optimizer.step()
            losses.append(loss.detach())
            grads.append(step_grads)
    adapters = {name: p.detach().clone() for name, p in layer.named_parameters() if "lora_" in name}
    return (
        losses,
        grads,
        adapters,
        adds.count(gate_up.size(0)),
        adds.count(qkv.size(0)),
        with_h.call_count + with_philox.call_count,
    )


def _saved_lora_output_checks(text, device, dropout_p):
    """A selective save of the packed gate/up projection after its LoRA add gives the same bits as saving the GEMM."""
    torch.manual_seed(31)
    config = MuseGlimmerTextConfig(**text)
    config._attn_implementation = "eager"
    stock = hf.MuseGlimmerTextDecoderLayer(config, layer_idx=0).requires_grad_(False)
    adapters = LoraConfig(lora_dropout=dropout_p, init_lora_weights=False)
    for owner, projections in (
        (stock.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
        (stock.mlp, ("gate_proj", "up_proj", "down_proj")),
    ):
        for name in projections:
            setattr(owner, name, LoraLinear(getattr(owner, name), "default", adapters, r=64, lora_alpha=128))
    stock.gradient_checkpointing = True
    stock._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)
    stock = stock.to(device=device, dtype=torch.bfloat16)
    saved = copy.deepcopy(stock)
    x = torch.randn((2, 384, stock.hidden_size), device=device, dtype=torch.bfloat16, requires_grad=True)
    cos, sin = torch.randn((2, 2, 384, config.head_dim), device=device, dtype=torch.bfloat16)
    dys = [torch.randn_like(x) / x.numel() for _ in range(3)]
    off = _train_saved_lora_layer(stock, False, x, cos, sin, dys)
    on = _train_saved_lora_layer(saved, True, x, cos, sin, dys)
    assert len(on[2]) == 14
    torch.testing.assert_close(on[:3], off[:3], atol=0, rtol=0)
    for a, b in zip(on[0], off[0], strict=True):
        assert torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))
    for actual, expected in zip(on[1], off[1], strict=True):
        for a, b in zip(actual, expected, strict=True):
            assert torch.equal(
                a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8)
            )
    for name in on[2]:
        assert torch.equal(on[2][name].contiguous().view(torch.uint8), off[2][name].contiguous().view(torch.uint8))
    # One forward and one replay per step: the saved projection drops the replayed gate/up add.
    assert off[3:5] == (2 * len(dys), 2 * len(dys)) and on[3:5] == (len(dys), 2 * len(dys)), (off[3:5], on[3:5])
    assert (off[5] > 0 and on[5] > 0) if dropout_p else (off[5] == 0 and on[5] == 0)


def _philox_lora_checks(device):
    """Fused zero-memory Philox LoRA: step-1 w_b==0 bit-exact and checkpoint preserve_rng_state bit-exact."""
    from peft import get_peft_model  # noqa: PLC0415

    torch.manual_seed(42)
    base = torch.nn.Sequential(torch.nn.Linear(4096, 6656, bias=False, device=device, dtype=torch.bfloat16))
    base[0].weight.requires_grad_(False)
    cfg = LoraConfig(r=64, lora_alpha=128, lora_dropout=0.05, target_modules=["0"], bias="none")
    model = get_peft_model(base, cfg).to(device=device, dtype=torch.bfloat16)
    lora_addmm.install_fast_peft_lora(model)
    model.train()
    x = torch.randn(1, 512, 4096, device=device, dtype=torch.bfloat16, requires_grad=True)
    y = model(x)
    assert type(y.grad_fn).__name__ == "_SingleLoRALinearPhiloxBackward"
    y_base = F.linear(x, model.base_model.model[0].base_layer.weight)
    torch.testing.assert_close(y, y_base, atol=0, rtol=0)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(0, 0.02)
    model.zero_grad()
    x1 = torch.randn(1, 512, 4096, device=device, dtype=torch.bfloat16, requires_grad=True)
    torch.manual_seed(123)
    y_eager = model(x1)
    y_eager.square().mean().backward()
    gx_e = x1.grad.clone()
    gwa_e = next(p.grad.clone() for n, p in model.named_parameters() if "lora_A" in n)
    gwb_e = next(p.grad.clone() for n, p in model.named_parameters() if "lora_B" in n)
    model.zero_grad()
    x2 = x1.detach().clone().requires_grad_(True)
    torch.manual_seed(123)
    y_ckpt = checkpoint(model, x2, use_reentrant=False, preserve_rng_state=True)
    y_ckpt.square().mean().backward()
    torch.testing.assert_close(y_eager, y_ckpt, atol=0, rtol=0)
    torch.testing.assert_close(gx_e, x2.grad, atol=0, rtol=0)
    torch.testing.assert_close(
        gwa_e, next(p.grad for n, p in model.named_parameters() if "lora_A" in n), atol=0, rtol=0
    )
    torch.testing.assert_close(
        gwb_e, next(p.grad for n, p in model.named_parameters() if "lora_B" in n), atol=0, rtol=0
    )


def _tensor_offload_checks(device):
    """TensorOffloader bypass and SAC round-trips reproduce exact bits and recycle pinned slots."""
    offloader = TensorOffloader(device)
    try:
        weight = torch.randn((512, 512), device=device, dtype=torch.bfloat16)
        excluded = frozenset({weight.untyped_storage().data_ptr()})
        x = torch.randn((2, 512, 512), device=device, dtype=torch.bfloat16)
        x_ref = x.detach().clone().requires_grad_(True)
        y_ref = (x_ref @ weight).square().sum()
        y_ref.backward()

        batch = offloader.prepare(
            min_bytes=1024, max_layers=2, max_bytes_per_layer=16 * 1024**2, excluded_storage_ptrs=excluded
        )
        assert batch is not None
        x_off = x.detach().clone().requires_grad_(True)
        with batch.bypass_hooks(0):
            y_off = (x_off @ weight).square().sum()
        assert batch.total_offloaded_bytes >= x.nbytes
        batch.prefetch_layer(0)
        y_off.backward()
        torch.testing.assert_close(y_off, y_ref, atol=0, rtol=0)
        torch.testing.assert_close(x_off.grad, x_ref.grad, atol=0, rtol=0)
    finally:
        offloader.close()


@gpu_test_main(exact_world_size=1, partial_state=False, prefix="muse_glimmer_fused_ops")
def run(_ctx):
    device = torch.device("cuda", torch.cuda.current_device())
    text = {**TINY_MUSE_GLIMMER_TEXT_CONFIG, "intermediate_size": 19968}
    config = MuseGlimmerConfig(
        text_config=text, vision_config=TINY_MUSE_GLIMMER_VISION_CONFIG, **TINY_MUSE_GLIMMER_WRAPPER_CONFIG
    )
    stock_norm, stock_mlp, stock_lora = (
        hf.MuseGlimmerTextCenteredRMSNorm.forward,
        hf.MuseGlimmerTextMLP.forward,
        LoraLinear.forward,
    )
    apply_family_patches(config, "sdpa")
    layer = hf.MuseGlimmerTextDecoderLayer(MuseGlimmerTextConfig(**text), layer_idx=0).to(device)
    _norm_checks(stock_norm, device)
    _mlp_checks(layer, stock_mlp, device)
    for adapter_dtype in (torch.float32, torch.bfloat16):
        _lora_checks(layer.mlp.up_proj, stock_lora, device, adapter_dtype)
    _packed_norm_checks(device)
    _packed_norm_rope_checks(device)
    _frozen_head_ce_checks(device)
    _gated_sigmoid_rounding_check(device)
    _rounded_swiglu_checks(device)
    _packed_glu_retained_checks(device)
    _packed_lora_warmup_and_frozen_h_checks(layer, device)
    _layer_bypass_warmup_check(device)
    _offload_graph_checks(device)
    for dropout_p in (0.0, 0.05):
        _saved_lora_output_checks(text, device, dropout_p)
    _philox_lora_checks(device)
    _tensor_offload_checks(device)
    checks = dict.fromkeys(
        (
            "centered_norm",
            "rounded_swiglu",
            "lora_addmm",
            "packed_norm",
            "packed_norm_rope",
            "frozen_head_ce",
            "gate_rounding",
            "retained_glu",
            "layer_bypass_warmup",
            "offload",
            "saved_lora_output",
            "philox_lora",
            "tensor_offload",
        ),
        True,
    )
    if torch.cuda.get_device_capability(device)[0] in (10, 12):
        _fa4_replay_checks(device)
        checks["fa4_replay"] = True
    return {"checks": checks}


if __name__ == "__main__":
    run()
