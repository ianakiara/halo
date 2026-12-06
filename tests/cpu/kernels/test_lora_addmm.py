import copy
from itertools import product
from types import MethodType

import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from torch.nn.modules.module import register_module_forward_hook
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint

from halo.kernels.lora_addmm import _LoRAAddmm, lora_addmm, peft_lora_forward


class _ScaleProbe(TorchDispatchMode):
    def __init__(self):
        self.addmms = 0
        self.foreach_muls = 0
        self.mul_shapes = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.ops.aten.addmm.default:
            self.addmms += 1
        if func is torch.ops.aten._foreach_mul_.Scalar:
            self.foreach_muls += 1
        if func is torch.ops.aten.mul.Tensor:
            self.mul_shapes.add(args[0].shape)
        return func(*args, **kwargs)


@pytest.fixture
def eligible_device(monkeypatch):
    # Exercise dispatch guards with real CPU tensors and CPU GEMMs.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))


@pytest.mark.parametrize("shape,strided", [((4, 5), False), ((2, 3, 5), False), ((0, 5), False), ((2, 3, 5), True)])
@pytest.mark.parametrize("scale", [2.0, 0.5, 1.5, 0.0, -0.75])
def test_addmm_matches_eager(shape, strided, scale):
    rng = torch.Generator().manual_seed(42)
    base = torch.randn(shape, dtype=torch.float64, generator=rng)
    h = torch.randn((*shape[:-1], 3), dtype=base.dtype, generator=rng)
    weight = torch.randn((shape[-1], h.shape[-1]), dtype=base.dtype, generator=rng)
    if strided:
        base, h, weight = base.transpose(0, 1), h.transpose(0, 1), weight.t().contiguous().t()
    inputs = tuple(t.requires_grad_() for t in (base, h, weight))
    grad = torch.randn_like(base) if not strided else torch.randn_like(base.transpose(0, 1)).transpose(0, 1)
    actual = _LoRAAddmm.apply(*inputs, scale)
    expected = base + F.linear(h, weight) * scale
    torch.testing.assert_close(actual, expected)
    actual_grads = torch.autograd.grad(actual, inputs, grad)
    torch.testing.assert_close(actual_grads, torch.autograd.grad(expected, inputs, grad))
    if base.numel() == 0:
        torch.testing.assert_close(actual_grads[2], torch.zeros_like(weight), atol=0, rtol=0)


@pytest.mark.parametrize("needs_grad", list(product((False, True), repeat=3)))
def test_addmm_saves_only_requested_backward_inputs(needs_grad):
    base = torch.ones((2, 3, 5), requires_grad=needs_grad[0])
    h = torch.ones((2, 3, 3), requires_grad=needs_grad[1])
    weight = torch.ones((5, 3), requires_grad=needs_grad[2])
    saved = []

    def pack(tensor):
        saved.append(tensor.shape)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        actual = _LoRAAddmm.apply(base, h, weight, 1.5)
    expected = base + F.linear(h, weight) * 1.5
    torch.testing.assert_close(actual, expected)
    expected_saved = [(6, 3)] * needs_grad[2] + [(5, 3)] * needs_grad[1]
    assert saved == expected_saved
    assert actual.requires_grad == any(needs_grad)
    if actual.requires_grad:
        inputs = tuple(t for t in (base, h, weight) if t.requires_grad)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), inputs), torch.autograd.grad(expected.sum(), inputs)
        )


def test_addmm_supports_second_derivatives_through_strided_h():
    rng = torch.Generator().manual_seed(45)
    base = torch.randn((2, 3, 2), dtype=torch.float64, generator=rng, requires_grad=True)
    h = torch.randn((3, 2, 1), dtype=torch.float64, generator=rng).transpose(0, 1).requires_grad_()
    weight = torch.randn((2, 1), dtype=torch.float64, generator=rng, requires_grad=True)
    assert torch.autograd.gradgradcheck(_LoRAAddmm.apply, (base, h, weight, 2.0))


@pytest.mark.parametrize("expanded_grad", [False, True])
def test_eligible_addmm_dispatches_once_and_scales_only_low_rank_gradients(eligible_device, expanded_grad):
    base = torch.ones((2, 5, 11), requires_grad=True)
    h = torch.ones((2, 5, 3), requires_grad=True)
    weight = nn.Linear(3, 11, bias=False)
    grad = torch.ones(11).expand_as(base) if expanded_grad else torch.ones_like(base)
    with _ScaleProbe() as probe:
        lora_addmm(base, h, weight, 1.5).backward(grad)
    assert probe.addmms == 1
    assert probe.mul_shapes == {(10, 3), (11, 3)}


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(("scale", "foreach"), [(2.0, True), (-0.5, True), (0.05, False)])
def test_backward_scaling_keeps_rounded_gemm_results(eligible_device, dtype, scale, foreach):
    rng = torch.Generator().manual_seed(81)
    base = torch.randn(2, 5, 11, generator=rng).to(dtype).requires_grad_()
    h = torch.randn(2, 5, 6, generator=rng).to(dtype)[..., ::2].requires_grad_()
    linear = nn.Linear(3, 11, bias=False, dtype=dtype)
    with torch.no_grad():
        linear.weight.copy_(torch.randn(11, 3, generator=rng))
    grad = torch.randn(5, 2, 22, generator=rng).to(dtype)[..., ::2].transpose(0, 1)
    grad[0, 0, 0] = torch.nan
    go = grad.reshape(-1, 11)
    expected = grad, (go @ linear.weight * scale).view_as(h), (go.t() @ h.reshape(-1, 3)) * scale

    with _ScaleProbe() as probe:
        actual = torch.autograd.grad(lora_addmm(base, h, linear, scale), (base, h, linear.weight), grad)
    assert probe.addmms == 1
    assert probe.foreach_muls == int(foreach)
    assert probe.mul_shapes == (set() if foreach else {(10, 3), (11, 3)})
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize("register_global", [False, True])
def test_lora_addmm_keeps_linear_forward_hooks(eligible_device, register_global):
    base, h = torch.ones((2, 5)), torch.ones((2, 3))
    linear = nn.Linear(3, 5, bias=False)
    register = register_module_forward_hook if register_global else linear.register_forward_hook
    with register(lambda module, inputs, output: output + 2), _ScaleProbe() as probe:
        actual = lora_addmm(base, h, linear, 1.5)
    assert probe.addmms == 0
    torch.testing.assert_close(actual, base + (F.linear(h, linear.weight) + 2) * 1.5)


def test_lora_addmm_keeps_linear_bias(eligible_device):
    base, h = torch.ones((2, 5)), torch.ones((2, 3))
    linear = nn.Linear(3, 5, bias=True)
    with torch.no_grad():
        linear.bias.fill_(2.0)
    torch.testing.assert_close(lora_addmm(base, h, linear, 1.5), base + linear(h) * 1.5)


def test_lora_addmm_uses_eager_arithmetic_for_mixed_dtypes(eligible_device):
    base = torch.ones((2, 5), dtype=torch.bfloat16)
    h = torch.ones((2, 3), dtype=torch.float32)
    linear = nn.Linear(3, 5, bias=False)

    with _ScaleProbe() as probe:
        actual = lora_addmm(base, h, linear, 1.5)

    assert probe.addmms == 0
    torch.testing.assert_close(actual, base + linear(h) * 1.5, atol=0, rtol=0)


def test_zero_scale_preserves_nonfinite_adapter_outputs(eligible_device):
    base, h = torch.ones((2, 5)), torch.full((2, 3), torch.nan)
    linear = nn.Linear(3, 5, bias=False)
    assert lora_addmm(base, h, linear, 0.0).isnan().all()


def test_lora_addmm_uses_regular_ops_under_vmap(eligible_device):
    base, h = torch.ones((2, 3, 5)), torch.ones((2, 3, 4))
    linear = nn.Linear(4, 5, bias=False)
    actual = torch.func.vmap(lambda base, h: lora_addmm(base, h, linear, 1.5))(base, h)
    torch.testing.assert_close(actual, base + linear(h) * 1.5)


@pytest.mark.parametrize("use_reentrant", [False, True])
@pytest.mark.parametrize("use_dora", [False, True])
@pytest.mark.parametrize("dropout", [0.0, 0.05])
def test_installed_peft_preserves_dropout_and_checkpoint_gradients(eligible_device, use_reentrant, use_dora, dropout):
    torch.manual_seed(18)
    config = LoraConfig(lora_dropout=dropout, init_lora_weights=False, use_dora=use_dora)
    base = nn.Linear(8, 12, bias=False).requires_grad_(False)
    layer = LoraLinear(base, "default", config, r=4, lora_alpha=8)
    reference = copy.deepcopy(layer)
    state = copy.deepcopy(layer.state_dict())
    parameters = {name: (p, p._version) for name, p in layer.named_parameters()}
    layer.lora_addmm_enabled = True
    layer.forward = MethodType(peft_lora_forward, layer)
    x = torch.randn(2, 3, 8)
    grad = torch.randn(2, 3, 12)

    def run(module):
        torch.manual_seed(123)
        leaf = x.detach().requires_grad_()
        with _ScaleProbe() as probe:
            result = checkpoint(module, leaf, use_reentrant=use_reentrant)
            result.backward(grad)
        assert module.base_layer.weight.grad is None
        return (result, leaf.grad, [p.grad for p in module.parameters()], torch.random.get_rng_state()), probe

    expected, stock_probe = run(reference)
    actual, probe = run(layer)
    assert stock_probe.addmms == 0 and bool(probe.addmms) == (not use_dora)
    assert probe.foreach_muls == int(not use_dora)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(layer.state_dict(), state, atol=0, rtol=0)
    assert dict(layer.named_parameters()).keys() == parameters.keys()
    for name, param in layer.named_parameters():
        original, version = parameters[name]
        assert param is original and param._version == version


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
