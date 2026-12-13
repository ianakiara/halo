import copy
from itertools import product

import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from torch.nn.modules.module import register_module_forward_hook
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint

from halo.kernels import lora_addmm as lora_mod
from halo.kernels.lora_addmm import (
    _apply_lora_b_slices,
    _grad_h_and_wb,
    _LoRAAddmm,
    apply_lora_b_slices,
    cublas_2d,
    grad_h_and_wb,
    has_module_call_hooks,
    install_fast_peft_lora,
    is_noop_dropout,
    is_philox_dropout,
    lora_addmm,
    packed_lora_linear,
    packed_lora_projection,
)
from halo.kernels.lora_philox import (
    _unpack_philox_seed,
    mix_philox_seed,
    next_philox_seed,
    philox_graph_seed_context,
)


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
    install_fast_peft_lora(layer)
    install_fast_peft_lora(layer)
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


class _SliceDispatchProbe(TorchDispatchMode):
    def __init__(self):
        self.addmm_inplace = 0
        self.addmm_out = 0
        self.copy_inplace = 0
        self.clones = 0
        self.cats = 0
        self.sums = 0
        self.to_copies = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.ops.aten.addmm_.default:
            self.addmm_inplace += 1
        elif func is torch.ops.aten.addmm.out:
            self.addmm_out += 1
        elif func is torch.ops.aten.copy_.default:
            self.copy_inplace += 1
        elif func is torch.ops.aten.clone.default:
            self.clones += 1
        elif func is torch.ops.aten.cat.default:
            self.cats += 1
        elif func is torch.ops.aten.sum.dim_IntList:
            self.sums += 1
        elif func is torch.ops.aten._to_copy.default:
            self.to_copies += 1
        return func(*args, **kwargs)


def _available_devices() -> list[str]:
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


@pytest.mark.parametrize("device_name", _available_devices())
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("inplace", [True, False])
@pytest.mark.parametrize("tail", [0, 7])
def test_apply_lora_b_slices_bitwise_parity_and_zero_self_copy(eligible_device, device_name, dtype, inplace, tail):
    device = torch.device(device_name)
    rng = torch.Generator().manual_seed(101)
    widths = (16, 8, 8)
    ranks = (4, 4, 6)
    scales = (2.0, -0.5, 1.25)
    rows = 12
    base_init = torch.randn((rows, sum(widths) + tail), generator=rng).to(device=device, dtype=dtype)
    h_slices = tuple(torch.randn((rows, r), generator=rng).to(device=device, dtype=dtype) for r in ranks)
    w_b_list = tuple(
        torch.randn((w, r), generator=rng).to(device=device, dtype=dtype) for w, r in zip(widths, ranks, strict=True)
    )

    expected = base_init.clone()
    offset = 0
    for width, h, wb, scale in zip(widths, h_slices, w_b_list, scales, strict=True):
        dst = expected.narrow(-1, offset, width)
        torch.addmm(dst, h, wb.t(), beta=1.0, alpha=scale, out=dst)
        offset += width

    base_arg = base_init.clone()
    base_ptr = base_arg.data_ptr()
    with _SliceDispatchProbe() as probe:
        actual = apply_lora_b_slices(base_arg, h_slices, w_b_list, widths, scales, inplace=inplace)

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert probe.addmm_inplace == len(widths)
    assert probe.addmm_out == 0
    assert probe.copy_inplace == 0
    if inplace:
        assert actual is base_arg and actual.data_ptr() == base_ptr and probe.clones == 0
    else:
        assert actual is not base_arg and probe.clones == 1
        torch.testing.assert_close(base_arg, base_init, atol=0, rtol=0)


@pytest.mark.parametrize("expanded", [False, True])
def test_apply_lora_b_slices_autograd_safe_with_multiple_slices(eligible_device, expanded):
    rng = torch.Generator().manual_seed(202)
    widths = (5, 7, 4)
    ranks = (3, 3, 2)
    scales = (2.0, 0.5, -1.5)
    rows = 6
    if expanded:
        base_leaf = torch.randn((1, sum(widths) + 3), dtype=torch.float32, generator=rng, requires_grad=True)
        base_in = base_leaf.expand(rows, -1)
    else:
        base_leaf = torch.randn((rows, sum(widths) + 3), dtype=torch.float32, generator=rng, requires_grad=True)
        base_in = base_leaf
    h_slices = tuple(torch.randn((rows, r), dtype=torch.float32, generator=rng, requires_grad=True) for r in ranks)
    w_b_list = tuple(
        torch.randn((w, r), dtype=torch.float32, generator=rng, requires_grad=True)
        for w, r in zip(widths, ranks, strict=True)
    )
    grad_out = torch.randn((rows, sum(widths) + 3), dtype=torch.float32, generator=rng)

    actual = _apply_lora_b_slices(base_in, h_slices, w_b_list, widths, scales, inplace=False)
    ref_parts = []
    offset = 0
    for width, h, wb, scale in zip(widths, h_slices, w_b_list, scales, strict=True):
        ref_parts.append(base_in.narrow(-1, offset, width) + (h @ wb.t()) * scale)
        offset += width
    ref_parts.append(base_in.narrow(-1, offset, 3))
    expected = torch.cat(ref_parts, dim=-1)

    torch.testing.assert_close(actual, expected)
    inputs = (base_leaf, *h_slices, *w_b_list)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, grad_out), torch.autograd.grad(expected, inputs, grad_out)
    )


@pytest.mark.parametrize("split_outputs", [False, True])
@pytest.mark.parametrize("inplace_base", [False, True])
@pytest.mark.parametrize("save_output", [False, True])
@pytest.mark.parametrize("tail", [0, 4])
@pytest.mark.parametrize("widths,ranks", [((16, 8, 8), (4, 4, 4)), ((12,), (4,))])
def test_packed_lora_linear_parity_and_zero_cat_backward(
    eligible_device, split_outputs, inplace_base, save_output, tail, widths, ranks
):
    torch.manual_seed(303)
    in_features = 10
    adapters = []
    for w, r in zip(widths, ranks, strict=True):
        base = nn.Linear(in_features, w, bias=False).requires_grad_(False)
        layer = LoraLinear(
            base, "default", LoraConfig(lora_dropout=0.0, init_lora_weights=False), r=r, lora_alpha=2 * r
        )
        adapters.append((layer, "default"))
    tail_weight = torch.randn((tail, in_features)) if tail else None
    packed_weight = torch.cat(
        [m.base_layer.weight.detach() for m, _ in adapters] + ([tail_weight] if tail_weight is not None else []), dim=0
    )
    x = torch.randn(2, 5, in_features, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    ref_modules = [copy.deepcopy(m) for m, _ in adapters]
    ref_outs = [m(x_ref) for m in ref_modules]
    if tail_weight is not None:
        ref_outs.append(F.linear(x_ref, tail_weight))
    expected = tuple(ref_outs) if split_outputs else torch.cat(ref_outs, dim=-1)

    actual = packed_lora_linear(
        x,
        packed_weight,
        tuple(adapters),
        split_outputs=split_outputs,
        inplace_base=inplace_base,
        save_output=save_output,
        frozen_tail_width=tail,
    )
    assert actual is not None
    if split_outputs:
        grad_outs = tuple(torch.randn_like(t) for t in expected)
        for act_t, exp_t in zip(actual, expected, strict=True):
            torch.testing.assert_close(act_t, exp_t)
        loss_act = sum((a * g).sum() for a, g in zip(actual, grad_outs, strict=True))
        loss_exp = sum((e * g).sum() for e, g in zip(expected, grad_outs, strict=True))
    else:
        grad_out = torch.randn_like(expected)
        torch.testing.assert_close(actual, expected)
        loss_act = (actual * grad_out).sum()
        loss_exp = (expected * grad_out).sum()

    with _SliceDispatchProbe() as bwd_probe:
        loss_act.backward()
    loss_exp.backward()
    if not split_outputs:
        assert bwd_probe.cats == 0
    torch.testing.assert_close(x.grad, x_ref.grad)
    for (m_act, name), m_ref in zip(adapters, ref_modules, strict=True):
        torch.testing.assert_close(m_act.lora_A[name].weight.grad, m_ref.lora_A[name].weight.grad)
        torch.testing.assert_close(m_act.lora_B[name].weight.grad, m_ref.lora_B[name].weight.grad)


def test_packed_lora_partial_need_h_and_weight_data_mutation(eligible_device):
    torch.manual_seed(404)
    in_features = 8
    adapters = []
    for idx, (w, r) in enumerate(((12, 4), (10, 6))):
        base = nn.Linear(in_features, w, bias=False).requires_grad_(False)
        layer = LoraLinear(
            base, "default", LoraConfig(lora_dropout=0.0, init_lora_weights=False), r=r, lora_alpha=2 * r
        )
        if idx == 0:
            layer.lora_A["default"].weight.requires_grad_(False)
        adapters.append((layer, "default"))
    packed_weight = torch.cat([m.base_layer.weight.detach() for m, _ in adapters], dim=0)
    x = torch.randn(4, in_features, requires_grad=False)
    ref_modules = [copy.deepcopy(m) for m, _ in adapters]

    actual = packed_lora_linear(x, packed_weight, tuple(adapters), split_outputs=False)
    expected = torch.cat([m(x) for m in ref_modules], dim=-1)
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(expected)
    actual.backward(grad)
    expected.backward(grad)
    assert adapters[0][0].lora_A["default"].weight.grad is None
    torch.testing.assert_close(
        adapters[1][0].lora_A["default"].weight.grad, ref_modules[1].lora_A["default"].weight.grad
    )
    # In-place .data mutation without bumping _version must immediately take effect (no stale weight cache).
    for m, name in adapters:
        m.lora_A[name].weight.data.zero_()
    out_zero = packed_lora_linear(x, packed_weight, tuple(adapters), split_outputs=False)
    torch.testing.assert_close(out_zero, F.linear(x, packed_weight), atol=0, rtol=0)


def test_packed_lora_projection_opcheck():
    torch.manual_seed(505)
    x_2d = torch.randn(4, 8)
    packed_weight = torch.randn(14, 8)
    h_slices = [torch.randn(4, 3), torch.randn(4, 2)]
    w_b_list = [torch.randn(6, 3), torch.randn(8, 2)]
    torch.library.opcheck(packed_lora_projection, (x_2d, packed_weight, h_slices, w_b_list, [6, 8], [2.0, 0.5]))


def test_grad_h_and_wb_fake_tensor_and_d_h_out(eligible_device):
    from torch._subclasses.fake_tensor import FakeTensorMode  # noqa: PLC0415

    with FakeTensorMode():
        d_slices = (torch.empty(4, 8, dtype=torch.bfloat16), torch.empty(4, 6, dtype=torch.bfloat16))
        h_slices = (torch.empty(4, 3, dtype=torch.bfloat16), torch.empty(4, 5, dtype=torch.bfloat16))
        w_b_list = (torch.empty(8, 3, dtype=torch.bfloat16), torch.empty(6, 5, dtype=torch.bfloat16))
        d_h_out = torch.empty(4, 8, dtype=torch.bfloat16)
        with torch.no_grad():
            d_hs, d_wbs = grad_h_and_wb(
                d_slices, h_slices, w_b_list, (2.0, 1.5), (True, True), (True, True), d_h_out=d_h_out
            )
        assert [t.shape for t in d_hs] == [(4, 3), (4, 5)]
        assert [t.shape for t in d_wbs] == [(8, 3), (6, 5)]


def test_philox_graph_seed_context_and_mix():
    cpu = torch.device("cpu")
    buf1 = torch.tensor([12345], dtype=torch.int32)
    buf2 = torch.tensor([67890], dtype=torch.int32)
    assert isinstance(next_philox_seed(cpu), int)
    with philox_graph_seed_context(buf1, start_salt=10):
        assert next_philox_seed(cpu) == (buf1, 10)
        assert next_philox_seed(cpu) == (buf1, 11)
        with philox_graph_seed_context(buf2):
            assert next_philox_seed(cpu) == (buf2, 0)
        assert next_philox_seed(cpu) == (buf1, 12)
        if torch.backends.mps.is_available():
            assert isinstance(next_philox_seed(torch.device("mps")), int)
    assert isinstance(next_philox_seed(cpu), int)
    with pytest.raises(RuntimeError), philox_graph_seed_context(buf1):
        raise RuntimeError("boom")
    assert isinstance(next_philox_seed(cpu), int)
    with pytest.raises(ValueError):
        with philox_graph_seed_context(torch.zeros(2, dtype=torch.int32)):
            pass
    with pytest.raises(ValueError):
        with philox_graph_seed_context(torch.zeros(1, dtype=torch.float32)):
            pass
    target = torch.zeros((2, 2))
    assert _unpack_philox_seed(42, target) == (target, 42, False)
    assert _unpack_philox_seed((buf1, 7), target) == (buf1, 7, True)
    mixed = {mix_philox_seed(987654321, salt) for salt in range(1000)}
    assert len(mixed) == 1000 and all(0 <= v <= 0x7FFFFFFF for v in mixed)


def test_philox_incremental_dx_bit_identity_and_fused_split_sum():
    rng = torch.Generator().manual_seed(606)
    d0, d1, d2 = (torch.randn((32, 64), dtype=torch.float32, generator=rng) for _ in range(3))
    m0, m1, m2 = (torch.rand((32, 64), generator=rng) >= 0.05 for _ in range(3))
    orig = torch.where(m0, d0, 0.0) + torch.where(m1, d1, 0.0) + torch.where(m2, d2, 0.0)
    inc = torch.where(m0, d0, 0.0)
    inc = inc + torch.where(m1, d1, 0.0)
    inc = inc + torch.where(m2, d2, 0.0)
    torch.testing.assert_close(inc, orig, atol=0, rtol=0)

    h_buf = torch.randn((3, 4, 16, 64), dtype=torch.float32, generator=rng)
    with _SliceDispatchProbe() as probe:
        out = h_buf.sum(dim=1, dtype=torch.bfloat16).unbind(0)
    assert probe.sums == 1 and probe.to_copies == 0
    assert len(out) == 3 and all(t.dtype == torch.bfloat16 and t.shape == (16, 64) for t in out)


def test_public_helper_exports(monkeypatch):
    assert lora_mod.peft_lora_reference is LoraLinear.forward
    assert apply_lora_b_slices is _apply_lora_b_slices
    assert grad_h_and_wb is _grad_h_and_wb
    mat = torch.randn(4, 6).t()
    assert cublas_2d(mat, 6, 4).data_ptr() == mat.data_ptr()
    ident = nn.Identity()
    assert is_noop_dropout(ident) and not has_module_call_hooks(ident)
    monkeypatch.setattr(nn.Identity, "forward", lambda self, x: x)
    assert not is_noop_dropout(ident)
    drop = nn.Dropout(0.05).train()
    assert is_philox_dropout(drop) and not is_noop_dropout(drop)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
