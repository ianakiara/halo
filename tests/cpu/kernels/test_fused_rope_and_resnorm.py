import pytest
import torch

from halo.kernels.centered_rmsnorm import fused_residual_centered_rmsnorm
from halo.kernels.fused_rope import fused_rotary_pos_emb, fused_weightless_rmsnorm_rope


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "axis, rotary, table_batch, seq", [(1, 128, 2, 7), (2, 96, 1, 7), (1, 128, 1, 0), (2, 96, 2, 0)]
)
def test_rotary_cpu_fallback(dtype, axis, rotary, table_batch, seq):
    rng = torch.Generator().manual_seed(47)

    def draw(*shape):
        return torch.randn(shape, generator=rng).to(dtype)

    q, k = (draw(2, seq, heads, 256)[..., ::2] for heads in (32, 2))
    if axis == 1:
        q, k = q.transpose(1, 2), k.transpose(1, 2)
    if seq:
        q[0, 0, 0, 0] = float("nan")
    inputs = (q.requires_grad_(), k.requires_grad_())
    cos = draw(table_batch, seq, rotary)
    sin = draw(table_batch, seq, rotary)
    result = fused_rotary_pos_emb(*inputs, cos, sin, axis)
    assert tuple(t.shape for t in result) == (q.shape, k.shape)
    c1, c2 = cos.unsqueeze(axis).chunk(2, dim=-1)
    s1, s2 = sin.unsqueeze(axis).chunk(2, dim=-1)
    deltas = tuple(draw(*x.shape) for x in inputs)
    dx = torch.autograd.grad(result, inputs, deltas)
    for x, y, dy, grad in zip(inputs, result, deltas, dx, strict=True):
        x1, x2, tail = x.split((rotary // 2, rotary // 2, 128 - rotary), dim=-1)
        dy1, dy2, dy_tail = dy.split((rotary // 2, rotary // 2, 128 - rotary), dim=-1)
        expected = torch.cat((x1 * c1 + (-x2) * s1, x2 * c2 + x1 * s2, tail), dim=-1)
        expected_grad = torch.cat((dy1 * c1 + dy2 * s2, dy2 * c2 - dy1 * s1, dy_tail), dim=-1)
        torch.testing.assert_close(y, expected, atol=0, rtol=0, equal_nan=True)
        torch.testing.assert_close(grad, expected_grad, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("width", [128, 6656])
@pytest.mark.parametrize("trainable", [False, True])
def test_residual_centered_norm_cpu_fallback(dtype, width, trainable):
    rng = torch.Generator().manual_seed(83)
    x, residual = torch.randn((2, 4, width * 2), generator=rng).to(dtype)[..., ::2].unbind(0)
    x[0, 9] = float("nan")
    x.requires_grad_()
    residual.requires_grad_()
    w = torch.randn(width, generator=rng).to(dtype).requires_grad_(trainable)
    inputs = (x, residual, w) if trainable else (x, residual)

    eps = 1e-6
    actual = fused_residual_centered_rmsnorm(x, residual, w, eps)
    updated = residual + x
    f = updated.float()
    norm = (f * torch.rsqrt(f.pow(2).mean(dim=-1, keepdim=True) + eps) * (1 + w.float())).to(dtype)
    expected = (updated, norm)
    assert actual[0][0].isnan().sum().item() == 1
    assert actual[1][0].isnan().all()
    assert actual[1][1:].isfinite().all()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)

    grads = tuple(torch.randn(x.shape, generator=rng).to(dtype) for _ in actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, grads),
        torch.autograd.grad(expected, inputs, grads),
        atol=0,
        rtol=0,
        equal_nan=True,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("has_rope, rotary", [(True, 128), (True, 96), (False, 128)])
@pytest.mark.parametrize("grad_mode", ["both", "q_only", "k_only"])
def test_weightless_norm_rope_cpu_fallback(dtype, has_rope, rotary, grad_mode):
    rng = torch.Generator().manual_seed(61)
    q = torch.randn((2, 5, 8, 128), generator=rng).to(dtype).requires_grad_(grad_mode != "k_only")
    k = torch.randn((2, 5, 2, 128), generator=rng).to(dtype).requires_grad_(grad_mode != "q_only")
    cos = torch.randn((1, 5, rotary), generator=rng).to(dtype) if has_rope else None
    sin = torch.randn((1, 5, rotary), generator=rng).to(dtype) if has_rope else None
    actual = fused_weightless_rmsnorm_rope(q, k, cos, sin, 1e-5, q_scale=3.87, k_scale=1.0, unsqueeze_dim=2)

    def reference(x, scale):
        xf = x.float()
        norm = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-5)).to(dtype) * scale
        if not has_rope:
            return norm
        x1, x2 = norm[..., :rotary].chunk(2, dim=-1)
        rotated = torch.cat((-x2, x1), dim=-1)
        return torch.cat(
            (norm[..., :rotary] * cos.unsqueeze(2) + rotated * sin.unsqueeze(2), norm[..., rotary:]), dim=-1
        )

    expected = (reference(q, 3.87), reference(k, 1.0))
    # The FP32 pow and rsqrt formulations can differ in their last few bits.
    atol, rtol = (2e-6, 1e-6) if dtype == torch.float32 else (0, 0)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    deltas = tuple(torch.randn(x.shape, generator=rng).to(dtype) for x in (q, k))
    inputs = tuple(x for x in (q, k) if x.requires_grad)

    def gradients(outputs):
        pairs = [(out, grad) for out, grad in zip(outputs, deltas, strict=True) if out.requires_grad]
        values, upstreams = zip(*pairs, strict=True)
        return torch.autograd.grad(values, inputs, upstreams)

    torch.testing.assert_close(gradients(actual), gradients(expected), atol=atol, rtol=rtol)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
