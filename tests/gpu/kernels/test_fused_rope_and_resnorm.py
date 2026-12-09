"""CUDA parity for the fused grouped-query rotary embedding and residual norm."""

import copy

import torch
from peft import LoraConfig
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from transformers.models.muse_glimmer import modeling_muse_glimmer as hf

from halo.kernels.centered_rmsnorm import fused_centered_rmsnorm, fused_residual_centered_rmsnorm
from halo.kernels.fused_rope import fused_rotary_pos_emb
from halo.kernels.lora_addmm import install_fast_peft_lora, lora_addmm
from tests.common.harness import gpu_test_main


def _assert_exact(actual, expected):
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)


def _check_rotary(device, dtype, axis, width, table_batch, *, seq=9, upcast=False):
    rng = torch.Generator(device=device).manual_seed(37)

    def draw(shape, dtype=dtype):
        return torch.randn(shape, device=device, dtype=dtype, generator=rng)

    q = draw((4, seq, 32, 256))[::2, :, :, ::2]
    k = draw((2, 2 * seq, 2, 128))[:, ::2]
    if axis == 1:
        q, k = q.transpose(1, 2), k.transpose(1, 2)
    table_dtype = torch.float32 if upcast else dtype
    cos = draw((table_batch, seq, 2 * width), table_dtype)[..., ::2]
    sin = draw((table_batch, seq, width), table_dtype)
    if seq:
        q[0, 0, 0, 0] = float("nan")
        sin[0, 1, width // 2] = float("nan")
    q.requires_grad_()
    k.requires_grad_()

    actual = fused_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=axis)
    stock = hf.apply_rotary_pos_emb(q[..., :width], k[..., :width], cos, sin, unsqueeze_dim=axis)
    expected = tuple(torch.cat((y, x[..., width:]), dim=-1) for y, x in zip(stock, (q, k), strict=True))
    _assert_exact(actual, expected)
    if seq:
        assert actual[0].grad_fn is actual[1].grad_fn
        assert actual[0][0, 0, 0, 0].isnan() and actual[0][0, 0, 0, width // 2].isnan()
    upstream = tuple(draw(y.shape, y.dtype) for y in actual)
    actual_grad = torch.autograd.grad(actual, (q, k), upstream, retain_graph=True)
    expect_grad = torch.autograd.grad(expected, (q, k), upstream, retain_graph=True)
    _assert_exact(actual_grad, expect_grad)
    if seq:
        dk, dq = torch.autograd.grad(actual[1], (k, q), upstream[1], allow_unused=True)
        assert dq is None
        _assert_exact(dk, expect_grad[1])


def _check_residual_norm(device, dtype, width, trainable):
    rng = torch.Generator(device=device).manual_seed(73)
    # Gaps before and between rows exercise the two input strides independently.
    x = torch.randn((4, width + 4), device=device, generator=rng).to(dtype)[:, 1 : width + 1]
    residual = torch.randn((4, width + 6), device=device, generator=rng).to(dtype)[:, 2 : width + 2]
    x[0, 4] = float("nan")
    x.requires_grad_()
    residual.requires_grad_()
    w = torch.full((width,), 0.25, device=device, dtype=dtype, requires_grad=trainable)
    inputs = (x, residual, w) if trainable else (x, residual)
    eps = 1e-6
    updated = residual + x
    unfused = fused_centered_rmsnorm(updated, w, eps)
    f = updated.float()
    stock = (f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps) * (1 + w.float())).to(dtype)

    actual = fused_residual_centered_rmsnorm(x, residual, w, eps)
    assert actual[0].grad_fn is actual[1].grad_fn
    assert actual[0][0].isnan().sum().item() == 1
    assert actual[1][0].isnan().all()
    assert actual[1][1:].isfinite().all()
    _assert_exact(actual, (updated, unfused))
    rtol = max(2e-6, torch.finfo(dtype).eps)
    torch.testing.assert_close(actual[1], stock, atol=2e-6, rtol=rtol, equal_nan=True)
    dy = torch.randn(x.shape, device=device, generator=rng).to(dtype)
    bypass = torch.full_like(dy, 0.5)
    dx = torch.autograd.grad(actual, inputs, (bypass, dy), retain_graph=True)
    _assert_exact(dx, torch.autograd.grad((updated, unfused), inputs, (bypass, dy), retain_graph=True))
    # Cancellation with the bypass can expose one ULP at the bypass scale near zero.
    atol = max(4e-6, 0.5 * torch.finfo(dtype).eps)
    torch.testing.assert_close(
        dx, torch.autograd.grad((updated, stock), inputs, (bypass, dy)), atol=atol, rtol=rtol, equal_nan=True
    )
    _assert_exact(
        torch.autograd.grad(actual[1], inputs, dy, retain_graph=True), torch.autograd.grad(unfused, inputs, dy)
    )
    bypass_grads = torch.autograd.grad(actual[0], inputs, bypass, allow_unused=True)
    _assert_exact(bypass_grads[:2], (bypass, bypass))
    if trainable:
        assert bypass_grads[2] is None

    post_normed = residual + fused_centered_rmsnorm(x, w, eps)
    post_fused = fused_centered_rmsnorm(x, w, eps, residual=residual)
    _assert_exact(post_fused, post_normed)
    dy = dy.t().contiguous().t()
    _assert_exact(torch.autograd.grad(post_fused, inputs, dy), torch.autograd.grad(post_normed, inputs, dy))

    def unexpected_save(_):
        raise AssertionError("A residual-only gradient needs no norm inputs")

    with torch.autograd.graph.saved_tensors_hooks(unexpected_save, lambda tensor: tensor):
        only_residual = fused_centered_rmsnorm(x.detach(), w.detach(), eps, residual=residual)
    dy.requires_grad_()
    (dr,) = torch.autograd.grad(only_residual, residual, dy, create_graph=True)
    _assert_exact(dr, dy)
    (d2r,) = torch.autograd.grad(dr.sum(), dy)
    _assert_exact(d2r, torch.ones_like(dy))


class _LoRABackwardOps(TorchDispatchMode):
    def __init__(self):
        self.addmms = []
        self.multiply = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.ops.aten.addmm.default:
            self.addmms.append((kwargs["beta"], kwargs["alpha"]))
        elif func in (torch.ops.aten.mul.Tensor, torch.ops.aten._foreach_mul_.Scalar):
            self.multiply += 1
        return func(*args, **kwargs)


def _check_lora_backward_scale(device, dtype):
    rng = torch.Generator(device=device).manual_seed(18)

    def draw(shape):
        return torch.randn(shape, device=device, dtype=dtype, generator=rng)

    base = draw((2, 64, 1024)).requires_grad_()
    h = draw((2, 64, 64)).requires_grad_()
    b = nn.Linear(64, 1024, bias=False, device=device, dtype=dtype)
    grad = draw((2, 64, 2048))[..., ::2]
    grad[0, 0, 0] = torch.nan
    go = grad.reshape(-1, 1024).contiguous()
    atol = {torch.bfloat16: 2e-2, torch.float16: 5e-3, torch.float32: 1e-5}[dtype]
    rtol = torch.finfo(dtype).eps
    for scale in (2.0, 0.05, -0.75):
        result = lora_addmm(base, h, b, scale)
        expected = grad, (go @ b.weight * scale).view_as(h), (go.t() @ h.reshape(-1, 64)) * scale
        with _LoRABackwardOps() as ops:
            actual = torch.autograd.grad(result, (base, h, b.weight), grad)
        assert ops.addmms == [(0.0, scale), (0.0, scale)] and ops.multiply == 0
        _assert_exact(actual[0], expected[0])
        torch.testing.assert_close(actual[1:], expected[1:], atol=atol, rtol=rtol, equal_nan=True)


def _check_lora_addmm(device, dtype):
    rng = torch.Generator(device=device).manual_seed(91)
    base = nn.Linear(256, 512, bias=False, device=device, dtype=dtype).requires_grad_(False)
    config = LoraConfig(lora_dropout=0.0, init_lora_weights=False)
    layer = LoraLinear(base, "default", config, r=64, lora_alpha=128).to(device=device, dtype=dtype)
    reference = copy.deepcopy(layer)
    install_fast_peft_lora(layer)
    x = torch.randn((2, 16, 256), device=device, dtype=dtype, generator=rng)
    grad = torch.randn((2, 16, 512), device=device, dtype=dtype, generator=rng)
    x_ref, x_opt = x.detach().requires_grad_(), x.detach().requires_grad_()
    out_ref, out_opt = reference(x_ref), layer(x_opt)
    ref_params = [p for p in reference.parameters() if p.requires_grad]
    opt_params = [p for p in layer.parameters() if p.requires_grad]
    grads_ref = torch.autograd.grad(out_ref, (x_ref, *ref_params), grad)
    grads_opt = torch.autograd.grad(out_opt, (x_opt, *opt_params), grad)
    tol = {"bfloat16": (2e-2, 2e-2), "float16": (5e-3, 5e-3), "float32": (1e-4, 1e-4)}[str(dtype).split(".")[-1]]
    torch.testing.assert_close(out_opt, out_ref, atol=tol[0], rtol=tol[1])
    for got, want in zip(grads_opt, grads_ref, strict=True):
        torch.testing.assert_close(got, want, atol=tol[0], rtol=tol[1])


@gpu_test_main(exact_world_size=1, partial_state=False, prefix="fused_rope_and_resnorm")
def run(_ctx):
    device = torch.device("cuda", torch.cuda.current_device())
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for axis in (1, 2):
            _check_rotary(device, dtype, axis, 128, 2)
            _check_rotary(device, dtype, axis, 96, 1, upcast=True)
            _check_rotary(device, dtype, axis, 128, 1, seq=0)
        for width in (128, 6656):
            for trainable in (False, True):
                _check_residual_norm(device, dtype, width, trainable)
        _check_lora_backward_scale(device, dtype)
        _check_lora_addmm(device, dtype)
    return {"checks": {"rotary": True, "residual_norm": True, "lora_addmm": True}}


if __name__ == "__main__":
    run()
