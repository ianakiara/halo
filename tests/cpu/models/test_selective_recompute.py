import sys
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, set_checkpoint_early_stop
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models import activation_offload, selective_recompute
from halo.models.activation_offload import BoundaryOffloader
from halo.models.attention.fa4_entry_points import fa4_varlen_fwd, replay_fa4_fwd, supports_fa4_saved_fwd
from halo.models.families import muse_glimmer
from halo.models.gradient_checkpointing import RecomputeScope, scoped_checkpoint_func
from halo.models.selective_recompute import (
    SKIP_CHECKPOINT,
    LayerMemoryCost,
    SavedOpRule,
    SelectiveFrozenMMController,
    build_frozen_mm_policy,
    install_layer_selective_recompute,
    install_selective_recompute,
)


class _LoRALayer(GradientCheckpointingLayer):
    def __init__(self, out_features=11):
        super().__init__()
        self.base = nn.Linear(8, out_features, bias=False).requires_grad_(False)
        self.other_base = nn.Linear(8, out_features, bias=False).requires_grad_(False)
        self.lora_a = nn.Linear(8, 3, bias=False)
        self.lora_b = nn.Linear(3, out_features, bias=False)
        self.dropout = nn.Dropout(0.05)
        self.gradient_checkpointing = True

    def forward(self, hidden_states):
        base = self.base(hidden_states) + self.other_base(hidden_states)
        return (base + self.lora_b(self.lora_a(self.dropout(hidden_states)))).sin()


def _synthetic_decoder_layers():
    layers = tuple(_LoRALayer() for _ in range(52))
    for layer in layers:
        layer.hidden_size = 6656
        layer.input_layernorm = nn.LayerNorm(1, dtype=torch.bfloat16)
        layer._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)
    return layers


class _OperationCounts(TorchDispatchMode):
    def __init__(self, layer):
        self.weights = {
            (proj.weight.data_ptr(), proj.in_features, proj.out_features, (1, proj.in_features)): name
            for name, proj in (
                ("base", layer.base),
                ("other_base", layer.other_base),
                ("lora_a", layer.lora_a),
                ("lora_b", layer.lora_b),
            )
        }
        self.counts = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.mm.default:
            weight = args[1]
            if (name := self.weights.get((weight.data_ptr(), *weight.shape, weight.stride()))) is not None:
                self.counts[name] += 1
        elif func is torch.ops.aten.sin.default:
            self.counts["sin"] += 1
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("keyword_input", [False, True])
def test_selective_checkpoint_caches_only_the_chosen_frozen_mm(keyword_input):
    torch.manual_seed(44)
    layer = _LoRALayer()
    x = torch.randn(2, 9, layer.base.in_features, requires_grad=True)
    parameters = (x, layer.lora_a.weight, layer.lora_b.weight)
    inner = scoped_checkpoint_func(partial(checkpoint, use_reentrant=False))
    layer._gradient_checkpointing_func = inner

    def run(after_forward):
        torch.manual_seed(35)
        with _OperationCounts(layer) as probe, set_checkpoint_early_stop(False):
            result = layer(hidden_states=x) if keyword_input else layer(x)
            after_forward()
            grads = torch.autograd.grad(result.square().sum(), parameters)
        return (result, grads, torch.get_rng_state()), probe.counts

    expected, stock = run(lambda: None)
    select_calls, policy_passes = [], set()
    selected = build_frozen_mm_policy((layer.base.weight,))

    def policy(ctx, op, *args, **kwargs):
        policy_passes.add(ctx.is_recompute)
        return selected(ctx, op, *args, **kwargs)

    current = policy

    def select(tokens):
        select_calls.append(tokens)
        return current

    def change_budget():
        nonlocal current
        current = None

    assert install_selective_recompute((layer,), select) == 1
    assert install_selective_recompute((layer,), select) == 0
    assert layer._gradient_checkpointing_func.__wrapped__ is inner
    actual, saved = run(change_budget)
    assert layer.gradient_checkpointing is True
    assert select_calls == [18] and False in policy_passes
    assert stock == Counter(base=2, other_base=2, lora_a=2, lora_b=2, sin=2)
    assert saved == stock - Counter(base=1)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    fallback, recomputed = run(lambda: None)
    assert select_calls == [18, 18] and recomputed == stock
    torch.testing.assert_close(fallback, expected, atol=0, rtol=0)


@pytest.mark.parametrize("mode", ["disabled", "reentrant", "custom_context"])
def test_selective_checkpoint_respects_existing_layer_configuration(mode):
    layer = _LoRALayer()
    kwargs = {"use_reentrant": mode == "reentrant"}
    if mode == "disabled":
        layer.gradient_checkpointing = False
    if mode == "custom_context":
        kwargs["context_fn"] = lambda: (nullcontext(), nullcontext())
    inner = partial(checkpoint, **kwargs)
    layer._gradient_checkpointing_func = inner
    assert install_selective_recompute((layer,), build_frozen_mm_policy((layer.base.weight,))) == 0
    assert layer._gradient_checkpointing_func is inner
    assert layer.gradient_checkpointing is (mode != "disabled")


def test_partial_layer_tiers_preserve_gradients_and_dropout_rng():
    torch.manual_seed(44)
    layers = tuple(_LoRALayer(out_features=8) for _ in range(4))
    x = torch.randn(2, 9, 8, requires_grad=True)
    parameters = (x, *(p for layer in layers for p in layer.parameters() if p.requires_grad))
    for layer in layers:
        layer._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)

    def run():
        torch.manual_seed(35)
        with ExitStack() as stack, set_checkpoint_early_stop(False):
            probes = [stack.enter_context(_OperationCounts(layer)) for layer in layers]
            result = x
            for layer in layers:
                result = layer(result)
            grads = torch.autograd.grad(result.square().sum(), parameters)
        counts = [(probe.counts["base"], probe.counts["other_base"]) for probe in probes]
        return tuple(t.view(torch.int32) for t in (result, *grads)), torch.get_rng_state(), counts

    expected_bits, expected_rng, stock_counts = run()
    controller = SelectiveFrozenMMController(
        tuple(((layer.base.weight,), (layer.other_base.weight,)) for layer in layers)
    )
    budget = 18 * 8 * x.element_size() * 6
    assert install_selective_recompute(layers, lambda tokens: controller.policy_for_budget(tokens, budget)) == 4
    actual_bits, actual_rng, saved_counts = run()

    assert stock_counts == [(2, 2)] * 4
    assert saved_counts == [(1, 2), (1, 2), (1, 1), (1, 1)]
    assert all(layer.gradient_checkpointing for layer in layers)
    torch.testing.assert_close(actual_bits, expected_bits, atol=0, rtol=0)
    assert torch.equal(actual_rng, expected_rng)


@pytest.mark.parametrize("keyword_input", [False, True])
@pytest.mark.parametrize("dropout_p", [0.0, 0.05])
def test_layer_policies_bypass_exactly_and_only_create_a_context_for_sac(keyword_input, dropout_p):
    torch.manual_seed(12)
    layers = tuple(_LoRALayer(out_features=8) for _ in range(3))
    checkpoints, forwards = [], Counter()
    x = torch.randn(2, 3, 8, requires_grad=True)
    parameters = (x, *(p for layer in layers for p in layer.parameters() if p.requires_grad))

    def recorded_checkpoint(layer, function, *args, use_reentrant, **kwargs):
        checkpoints.append((layer, "context_fn" in kwargs))
        return checkpoint(function, *args, use_reentrant=use_reentrant, **kwargs)

    for layer in layers:
        layer._gradient_checkpointing_func = partial(recorded_checkpoint, layer, use_reentrant=False)
        layer.dropout.p = dropout_p

    def run():
        torch.manual_seed(91)
        with ExitStack() as stack, set_checkpoint_early_stop(False):
            for layer in layers:

                def record(_module, _args, owner=layer):
                    forwards[owner] += 1

                stack.enter_context(layer.lora_a.register_forward_pre_hook(record))
            result = x
            for layer in layers:
                result = layer(hidden_states=result) if keyword_input else layer(result)
            grads = torch.autograd.grad(result.square().sum(), parameters)
        return tuple(value.view(torch.int32) for value in (result, *grads)), torch.get_rng_state()

    expected, expected_rng = run()
    assert [forwards[layer] for layer in layers] == [2, 2, 2]
    assert checkpoints == [(layer, False) for layer in layers]
    checkpoints.clear()
    forwards.clear()

    bypass, sac, plain = layers
    decisions = {bypass: SKIP_CHECKPOINT, sac: build_frozen_mm_policy((sac.base.weight,))}
    assert (
        install_layer_selective_recompute(layers, lambda layer, tokens: decisions.get(layer) if tokens == 6 else None)
        == 3
    )
    assert install_layer_selective_recompute(layers, lambda _layer, _tokens: None) == 0
    actual, actual_rng = run()

    assert [forwards[layer] for layer in layers] == [1, 2, 2]
    assert checkpoints == [(sac, True), (plain, False)]
    assert all(layer.gradient_checkpointing is True for layer in layers)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert torch.equal(actual_rng, expected_rng)


@pytest.mark.parametrize(
    "guard", ["dropout_no_rng_preserve", "attention_dropout", "offload", "caller_context", "outer_scope"]
)
def test_layer_bypass_keeps_checkpoint_when_a_guard_is_active(guard):
    layer = _LoRALayer()
    layer.dropout.p = 0.1 if guard == "dropout_no_rng_preserve" else 0.0
    layer.self_attn = SimpleNamespace(attention_dropout=0.1 if guard == "attention_dropout" else 0.0)
    x = torch.randn(1, 9, 8, requires_grad=True)
    checkpoints, offloads, saved = [], [], []

    def recorded_checkpoint(function, *args, use_reentrant, **kwargs):
        checkpoints.append(kwargs)
        return checkpoint(function, *args, use_reentrant=use_reentrant, **kwargs)

    def pack(tensor):
        saved.append(tensor.shape)
        return tensor.detach()

    @contextmanager
    def offload():
        offloads.append(True)
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda value: value):
            yield

    def run():
        torch.manual_seed(37)
        with RecomputeScope() if guard == "outer_scope" else nullcontext():
            if guard == "caller_context":
                output = layer._gradient_checkpointing_func(
                    partial(type(layer).forward.__wrapped__, layer),
                    x,
                    context_fn=lambda: (nullcontext(), nullcontext()),
                )
            else:
                output = layer(x)
        grad = torch.autograd.grad(output.sum(), x)[0]
        return output.view(torch.int32), grad.view(torch.int32), torch.get_rng_state()

    ckpt_kwargs = {"use_reentrant": False}
    if guard == "dropout_no_rng_preserve":
        ckpt_kwargs["preserve_rng_state"] = False
    layer._gradient_checkpointing_func = partial(recorded_checkpoint, **ckpt_kwargs)
    expected = run()
    checkpoints.clear()
    assert (
        install_layer_selective_recompute(
            (layer,),
            lambda _layer, _tokens: SKIP_CHECKPOINT,
            offload_hooks_for_tokens=lambda tokens: offload() if guard == "offload" and tokens >= 8 else None,
        )
        == 1
    )
    torch.testing.assert_close(run(), expected, atol=0, rtol=0)
    assert len(checkpoints) == 1
    assert ("context_fn" in checkpoints[0]) is (guard == "caller_context")
    assert len(offloads) == (1 if guard == "offload" else 0)
    assert (x.shape in saved) is (guard == "offload")
    assert layer.gradient_checkpointing is True


def test_policy_cache_reuses_budget_intervals_and_rechecks_shrinking_headroom(monkeypatch):
    layer = _LoRALayer()
    controller = SelectiveFrozenMMController((((layer.base.weight,), (layer.other_base.weight,)),))
    build_policy = Mock(wraps=build_frozen_mm_policy)
    monkeypatch.setattr(selective_recompute, "build_frozen_mm_policy", build_policy)

    tokens = 18
    cost = tokens * layer.base.out_features * layer.base.weight.element_size()
    assert controller.policy_for_budget(tokens, 0) is None
    assert controller.policy_for_budget(tokens, -1) is None
    first = controller.policy_for_budget(tokens, cost)
    assert controller.policy_for_budget(tokens, cost) is first
    assert controller.policy_for_budget(tokens, 2 * cost - 1) is first
    second = controller.policy_for_budget(tokens, 2 * cost)
    assert second is not first
    assert controller.policy_for_budget(2 * tokens, cost) is None
    assert controller.policy_for_budget(tokens, cost - 1) is None
    assert controller.policy_for_budget(tokens, cost) is first
    assert build_policy.call_count == 2


# 16k under the 8 GiB long reserve: 95.6 - 8 - 74.7 - 2.5 = 10.4 GiB funds 30 layers of 0.34375 GiB; under the plain
# 4 GiB reserve (long reserve 0) 14.4 GiB funds 41.
@pytest.mark.parametrize(
    "tokens, peak_gib, long_reserve_mib, expected_layers",
    [(16384, 74.7, "0", 41), (16384, 74.7, None, 12), (32768, 91.9, None, 0)],
)
def test_glimmer_selective_recompute_long_batch_budget(
    monkeypatch, tokens, peak_gib, long_reserve_mib, expected_layers
):
    if long_reserve_mib is not None:
        monkeypatch.setenv("HALO_MUSE_GLIMMER_LONG_DEVICE_RESERVE_MIB", long_reserve_mib)
    # Release BF16 widths for down plus QKV when packed, or down plus KV when split.
    packed = tuple(torch.empty(11264, 1, dtype=torch.bfloat16) for _ in range(52))
    unpacked = tuple(torch.empty(7168, 1, dtype=torch.bfloat16) for _ in range(52))
    layers = _synthetic_decoder_layers()
    controller = muse_glimmer._MuseGlimmerSelectiveRecompute(
        layers,
        tuple(((w,),) for w in packed),
        torch.device("cuda:0"),
        unpacked_layer_tiers=tuple(((w,),) for w in unpacked),
    )
    monkeypatch.setattr(controller._offloader, "prepare", lambda *_: None)
    ids = {"input_ids": torch.zeros((1, tokens), dtype=torch.long)}
    gib = 1024**3
    total, peak = int(95.6 * gib), int(peak_gib * gib)
    live_memory = Mock(return_value=(total - peak, total))
    monkeypatch.setattr(torch.cuda, "mem_get_info", live_memory)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _device: 60 * gib)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device: peak)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _device: peak)

    for step in (0, 1):
        with controller.for_batch(ids, step):
            assert all(controller.policy_for_layer(layer, tokens) is None for layer in layers)
        controller.on_step_end(None, None, None)

    with controller.for_batch(ids, 2):
        policies = [controller.policy_for_layer(layer, tokens) for layer in layers]
        if expected_layers:
            op = torch.ops.aten.mm.default
            selected = [i for i, policy in enumerate(policies) if policy is not None]
            assert selected == list(range(52 - expected_layers, 52))
            for i in selected:
                assert policies[i](None, op, None, packed[i].t()) is CheckpointPolicy.MUST_SAVE
                assert policies[i](None, op, None, unpacked[i].t()) is CheckpointPolicy.PREFER_RECOMPUTE
        else:
            assert not any(policies)
    live_memory.assert_called_once_with(torch.device("cuda:0"))


@pytest.mark.parametrize(
    "tokens, budget_gib, expected_bypass",
    [(1024, 20, 52), (2048, 25, 46), (4096, 24, 20), (8192, 22, 8), (16384, 22, 0)],
)
def test_glimmer_layer_bypass_uses_measured_peak_and_live_headroom(monkeypatch, tokens, budget_gib, expected_bypass):
    monkeypatch.setenv("HALO_MUSE_GLIMMER_LAYER_BYPASS", "1")
    layers = _synthetic_decoder_layers()
    weights = [torch.empty(6656, 1, dtype=torch.bfloat16) for _ in layers]
    costs = tuple(LayerMemoryCost(279837 if i % 4 == 3 else 280426, 4898816) for i in range(len(layers)))
    controller = muse_glimmer._MuseGlimmerSelectiveRecompute(
        layers, tuple(((w,),) for w in weights), torch.device("cuda:0"), layer_costs=costs
    )
    inputs = {"input_ids": torch.zeros((1, tokens), dtype=torch.long), "use_cache": False}
    gib = 1024**3
    allocated, peak = 59 * gib, 62 * gib
    free = budget_gib * gib + muse_glimmer._PROJECTION_MEMORY_MARGIN
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: allocated)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _d: peak)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: peak)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (free, 128 * gib))

    def decisions():
        return [controller.policy_for_layer(layer, tokens) for layer in layers]

    for step in (0, 1):
        with controller.for_batch(inputs, step):
            assert decisions() == [None] * 52
        controller.on_step_end(None, None, None)

    with controller.for_batch(inputs, 2):
        plan = decisions()
        bypassed = [i for i, decision in enumerate(plan) if decision is SKIP_CHECKPOINT]
        assert bypassed == list(range(52 - expected_bypass, 52))
        if 0 < expected_bypass < 52:
            assert all(decision is not None for decision in plan)
            assert any(callable(decision) for decision in plan)
        used = sum(costs[i].bytes_per_token * tokens + costs[i].fixed_bytes for i in bypassed)
        used += sum(
            tokens * w.size(0) * w.element_size()
            for w, decision in zip(weights, plan, strict=True)
            if callable(decision)
        )
        assert used <= budget_gib * gib
    assert decisions() == [None] * 52

    new_shape = {**inputs, "input_ids": inputs["input_ids"].view(2, -1)}
    with controller.for_batch(new_shape, 2):
        assert decisions() == [None] * 52

    # Additional live allocations consume the entire budget for the previously calibrated shape.
    allocated += budget_gib * gib
    with controller.for_batch(inputs, 3):
        assert decisions() == [None] * 52


def test_layer_bypass_never_starves_sac_tiers():
    # Two SAC tiers across 4 layers cost 4 * (16 + 16) = 128 bytes/token; partial budget (96) must stay pure SAC.
    tiers = tuple(
        ((torch.empty(8, 1, dtype=torch.bfloat16),), (torch.empty(8, 1, dtype=torch.bfloat16),)) for _ in range(4)
    )
    costs = tuple(LayerMemoryCost(64, 0) for _ in range(4))
    controller = SelectiveFrozenMMController(tiers)
    partial_plan = controller.layer_policies_for_budget(1, 96, layer_costs=costs)
    assert len(partial_plan) == 4
    assert all(callable(decision) for decision in partial_plan.values())
    # Once all SAC tiers fit (128) plus one layer's bypass delta (32 -> 160), only the last layer upgrades to bypass.
    upgrade_plan = controller.layer_policies_for_budget(1, 160, layer_costs=costs)
    assert upgrade_plan[3] is SKIP_CHECKPOINT
    assert all(callable(upgrade_plan[i]) for i in (0, 1, 2))
    # Full budget (4 * 64 = 256) upgrades all 4 layers to bypass.
    full_plan = controller.layer_policies_for_budget(1, 256, layer_costs=costs)
    assert all(full_plan[i] is SKIP_CHECKPOINT for i in range(4))


@pytest.mark.parametrize("offload, enabled", [(True, True), (False, False), (False, True)])
def test_glimmer_layer_bypass_respects_offload_cutoff_and_opt_out(monkeypatch, offload, enabled):
    tokens = 1024
    monkeypatch.setenv("HALO_MUSE_GLIMMER_OFFLOAD_MIN_TOKENS", str(tokens if offload else 0))
    monkeypatch.setenv("HALO_MUSE_GLIMMER_LAYER_BYPASS", str(int(enabled)))
    (layer,) = _synthetic_decoder_layers()[:1]
    controller = muse_glimmer._MuseGlimmerSelectiveRecompute(
        (layer,), (((layer.base.weight,),),), torch.device("cuda:0"), layer_costs=(LayerMemoryCost(280426, 4898816),)
    )
    batch = Mock(hooks=nullcontext) if offload else None
    monkeypatch.setattr(controller._offloader, "prepare", lambda *_: batch)
    inputs = {"input_ids": torch.zeros((1, tokens), dtype=torch.long), "use_cache": False}
    gib = 1024**3
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 59 * gib)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _d: 62 * gib)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 62 * gib)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (34 * gib, 96 * gib))
    for step in (0, 1):
        with controller.for_batch(inputs, step):
            assert controller.policy_for_layer(layer, tokens) is None
        controller.on_step_end(None, None, None)

    with controller.for_batch(inputs, 2):
        decision = controller.policy_for_layer(layer, tokens)
        if offload or not enabled:
            assert callable(decision)
        else:
            assert decision is SKIP_CHECKPOINT
        assert (controller.offload_hooks_for_tokens(tokens) is not None) is offload


def test_selective_controller_prices_saved_op_rules():
    down = torch.empty(6656, 1, dtype=torch.bfloat16)
    op = torch.ops.halo.fa4_varlen_fwd.default
    rules = [SavedOpRule(op, layer_id, 8320) for layer_id in range(13)]
    tiers = [((), (rule,)) for rule in rules[:-1]] + [((down,), (rules[-1],))]
    controller = SelectiveFrozenMMController(tiers)
    tokens = 32768
    down_cost = tokens * 6656 * 2
    op_cost = tokens * 8320
    assert controller.policy_for_budget(tokens, op_cost - 1) is None
    p0 = controller.policy_for_budget(tokens, op_cost)
    assert p0(None, op, layer_id=rules[-1].layer_id) is CheckpointPolicy.MUST_SAVE
    p1 = controller.policy_for_budget(tokens, down_cost)
    assert p1(None, torch.ops.aten.mm.default, None, down.t()) is CheckpointPolicy.MUST_SAVE
    assert p1(None, op, layer_id=rules[-1].layer_id) is CheckpointPolicy.PREFER_RECOMPUTE
    p2 = controller.policy_for_budget(tokens, down_cost + op_cost)
    selected = [rule.layer_id for rule in rules if p2(None, op, layer_id=rule.layer_id) is CheckpointPolicy.MUST_SAVE]
    assert selected == [rules[-1].layer_id]
    fa4_first = SelectiveFrozenMMController([tier[::-1] for tier in tiers])
    p3 = fa4_first.policy_for_budget(tokens, down_cost)
    assert p3(None, op, layer_id=rules[-1].layer_id) is CheckpointPolicy.MUST_SAVE
    assert p3(None, torch.ops.aten.mm.default, None, down.t()) is CheckpointPolicy.PREFER_RECOMPUTE
    off = controller.policy_for_budget(tokens, down_cost + op_cost, allow_saved_ops=False)
    assert off(None, op, layer_id=rules[-1].layer_id) is CheckpointPolicy.PREFER_RECOMPUTE

    plan = fa4_first.layer_policies_for_budget(tokens, 8 * op_cost)
    assert set(plan) == set(range(5, 13))
    assert all(policy(None, op, layer_id=index) is CheckpointPolicy.MUST_SAVE for index, policy in plan.items())
    assert plan[12](None, torch.ops.aten.mm.default, None, down.t()) is CheckpointPolicy.PREFER_RECOMPUTE


@pytest.mark.parametrize("num_values, extra, supported", [(5, None, True), (2, None, False), (5, 1, False)])
def test_fa4_saved_forward_checks_b37_abi_without_grad(monkeypatch, num_values, extra, supported):
    def internal_forward(q, _k, _v):
        assert not torch.is_grad_enabled()
        result = (q + 1, q.new_zeros(1, dtype=torch.float32), None, extra, None)
        return result[:num_values]

    def entry(q, k, v, **_kwargs):
        result = cute.interface._flash_attn_fwd(q, k, v)
        return result[:2]

    module = ModuleType("flash_attn")
    cute = ModuleType("flash_attn.cute")
    module.cute = cute
    cute.interface = SimpleNamespace(_flash_attn_fwd=internal_forward)
    cute.flash_attn_func = cute.flash_attn_varlen_func = entry
    monkeypatch.setitem(sys.modules, "flash_attn", module)
    monkeypatch.setitem(sys.modules, "flash_attn.cute", cute)

    device = torch.device("cpu")
    supports_fa4_saved_fwd.cache_clear()
    try:
        assert supports_fa4_saved_fwd(device, torch.float32, heads=2, kv_heads=1, head_dim=8) is supported
        q = torch.zeros((1, 4, 2, 8))
        k = v = torch.zeros((1, 4, 1, 8))
        out, lse, verified = fa4_varlen_fwd(q, k, v, None, None, 4, 4, 1.0, True, False, layer_id=2)
        assert verified is supported
        if supported:
            with replay_fa4_fwd(out, lse):
                replay = cute.interface._flash_attn_fwd(q, k, v)
            assert len(replay) == 5 and replay[2:] == (None, None, None)
            assert replay[0] is out and replay[1] is lse
        assert q.count_nonzero().item() == 0
    finally:
        supports_fa4_saved_fwd.cache_clear()


@pytest.mark.parametrize("fail_after", [None, 1])
def test_offload_pool_budgets_rounded_incremental_bytes(monkeypatch, fail_after):
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.setenv("HALO_MUSE_GLIMMER_OFFLOAD_MIN_TOKENS", "1")
    monkeypatch.setenv("HALO_MUSE_GLIMMER_OFFLOAD_SHORT_KEEP_LAYERS", "0")
    monkeypatch.setenv("HALO_MUSE_GLIMMER_OFFLOAD_HOST_RESERVE_MIB", "0")
    empty = torch.empty
    sizes = []
    monkeypatch.setattr(activation_offload, "_available_host_memory_bytes", lambda: 256 - sum(sizes))

    def allocate(size, *, dtype, pin_memory):
        assert pin_memory
        if len(sizes) == fail_after:
            raise RuntimeError("pinned allocation failed")
        buffer = empty(size, dtype=dtype)
        sizes.append(buffer.nbytes)
        return buffer

    monkeypatch.setattr(torch, "empty", allocate)
    offloader = BoundaryOffloader(torch.device("cuda:0"))
    args = (3, 3, torch.bfloat16, 3)
    first = offloader.prepare(*args)
    assert first is not None
    assert sizes == [32] * (3 if fail_after is None else 1)
    second = offloader.prepare(*args)
    if fail_after is None:
        assert second is not None
        assert sizes == [32] * 5
        second.close()
    else:
        assert second is None
        assert sizes == [32]
    first.close()
    reused = offloader.prepare(*args)
    assert reused is not None
    reused.close()
    assert sizes == [32] * (5 if fail_after is None else 1)
    offloader.close()
    assert offloader.prepare(*args) is None


def test_glimmer_32k_offload_and_very_long_tiers_enable_fa4_and_down_proj(monkeypatch):
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.setenv("HALO_MUSE_GLIMMER_OFFLOAD_HOST_RESERVE_MIB", "0")
    monkeypatch.setattr(activation_offload, "_available_host_memory_bytes", lambda: 64 * 1024**3)
    offloader = BoundaryOffloader(torch.device("cuda:0"))
    with monkeypatch.context() as allocation:
        allocation.setattr(
            torch, "empty", lambda size, *, dtype, pin_memory: torch.empty_strided((0,), (1,), dtype=dtype)
        )
        batch = offloader.prepare(32768, 6656, torch.bfloat16, 52)
    assert batch is not None and len(batch._slots) == 52
    batch.close()
    offloader.close()

    down = [torch.empty(6656, 1, dtype=torch.bfloat16) for _ in range(52)]
    op = torch.ops.halo.fa4_varlen_fwd.default
    fa4_rules = [SavedOpRule(op, idx, 32 * (128 * 2 + 4)) if idx % 4 == 3 else None for idx in range(52)]
    long_tiers = tuple(((d,), (r,) if r is not None else ()) for d, r in zip(down, fa4_rules, strict=True))
    very_long_tiers = tuple(((r,) if r is not None else (), (d,)) for d, r in zip(down, fa4_rules, strict=True))
    layers = _synthetic_decoder_layers()
    controller = muse_glimmer._MuseGlimmerSelectiveRecompute(
        layers,
        tuple(((d,),) for d in down),
        torch.device("cuda:0"),
        long_layer_tiers=long_tiers,
        very_long_layer_tiers=very_long_tiers,
    )
    tokens = 32768
    ids = {"input_ids": torch.zeros((1, tokens), dtype=torch.long), "use_cache": False}
    gib = 1024**3
    total, peak = int(95.6 * gib), int(74.0 * gib)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (total - peak, total))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 59 * gib)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: peak)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _d: peak)
    monkeypatch.setattr(controller._offloader, "prepare", lambda *_: None)
    for step in (0, 1):
        with controller.for_batch(ids, step):
            assert all(controller.policy_for_layer(layer, tokens) is None for layer in layers)
        controller.on_step_end(None, None, None)
    with controller.for_batch(ids, 2):
        policies = [controller.policy_for_layer(layer, tokens) for layer in layers]
        saved_fa4 = [
            i
            for i in range(3, 52, 4)
            if policies[i] and policies[i](None, op, layer_id=i) is CheckpointPolicy.MUST_SAVE
        ]
        saved_down = [
            i
            for i, (w, policy) in enumerate(zip(down, policies, strict=True))
            if policy and policy(None, torch.ops.aten.mm.default, None, w.t()) is CheckpointPolicy.MUST_SAVE
        ]
        assert len(saved_fa4) == 0 and len(saved_down) >= 10


def test_debug_checkpoint_refuses_selective_recompute_and_offload_slots_key_baseline(monkeypatch):
    layer = _LoRALayer()
    layer._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False, debug=True)
    assert install_layer_selective_recompute((layer,), lambda _layer, _tokens: SKIP_CHECKPOINT) == 0

    layers = _synthetic_decoder_layers()
    packed = tuple(torch.empty(11264, 1, dtype=torch.bfloat16) for _ in range(52))
    controller = muse_glimmer._MuseGlimmerSelectiveRecompute(
        layers, tuple(((w,),) for w in packed), torch.device("cuda:0")
    )
    slots_state = [SimpleNamespace(slot_count=50, hooks=lambda: nullcontext(), close=lambda: None)]
    monkeypatch.setattr(controller._offloader, "prepare", lambda *_: slots_state[0])
    ids = {"input_ids": torch.zeros((1, 8192), dtype=torch.long)}
    gib = 1024**3
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (40 * gib, 96 * gib))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _: 50 * gib)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: 56 * gib)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _: 56 * gib)
    for step in (0, 1):
        with controller.for_batch(ids, step):
            pass
        controller.on_step_end(None, None, None)
    # Losing offload slots must recalibrate instead of reusing the offloaded peak.
    slots_state[0] = None
    with controller.for_batch(ids, 2):
        assert all(controller.policy_for_layer(layer, 8192) is None for layer in layers)


@pytest.mark.parametrize("mark", ["allocated", "reserved"])
def test_glimmer_planner_gives_back_what_a_plan_spent_past_its_cap(monkeypatch, mark):
    monkeypatch.setenv("HALO_MUSE_GLIMMER_LONG_DEVICE_RESERVE_MIB", "8192")
    widths = tuple(torch.empty(11264, 1, dtype=torch.bfloat16) for _ in range(52))
    layers = _synthetic_decoder_layers()
    controller = muse_glimmer._MuseGlimmerSelectiveRecompute(
        layers, tuple(((w,),) for w in widths), torch.device("cuda:0")
    )
    monkeypatch.setattr(controller._offloader, "prepare", lambda *_: None)
    tokens, gib = 16384, 1024**3
    ids = {"input_ids": torch.zeros((1, tokens), dtype=torch.long)}
    total, peak = int(95.6 * gib), int(74.7 * gib)
    marks = {"allocated": peak, "reserved": peak}
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (total - peak, total))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 60 * gib)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: peak)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _d: marks["allocated"])
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _d: marks["reserved"])

    def step(index, real_mark=None):
        with controller.for_batch(ids, index):
            planned = sum(controller.policy_for_layer(layer, tokens) is not None for layer in layers)
            if real_mark is not None:
                marks[mark] = real_mark
        controller.on_step_end(None, None, None)
        return planned

    assert step(0) == step(1) == 0
    cap = total - controller._long_device_reserve
    # 8 GiB long reserve: 95.6 - 8 - 74.7 - 2.5 = 10.4 GiB funds 30 layers of 0.34375 GiB. The real mark ends 3 GiB past
    # the cap.
    assert step(2, real_mark=cap + 3 * gib) == 30
    # 7.4 GiB funds 21. The mark is not reset between steps here, so the stale mark is charged once, not every step.
    assert step(3) == 21
    assert step(4) == 21


def test_single_row_varlen_batch_keeps_direct_fa4_and_layer_bypass(monkeypatch):
    """Regression guard for the cc08a81d batch-1 cliff: DataCollatorForCompletionOnlyLM attaches
    ``cu_seq_lens_q/k=[0, S]`` on every single-row batch; direct FA4 and layer bypass must stay active."""
    layers = _synthetic_decoder_layers()
    widths = tuple(torch.empty(4096, 1, dtype=torch.bfloat16) for _ in range(52))
    controller = muse_glimmer._MuseGlimmerSelectiveRecompute(
        layers,
        tuple(((w,),) for w in widths),
        torch.device("cuda:0"),
        layer_costs=(LayerMemoryCost(200_000, 0),) * len(layers),
    )
    monkeypatch.setattr(controller._offloader, "prepare", lambda *_: None)
    gib = 1024**3
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (40 * gib, 96 * gib))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 55 * gib)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 56 * gib)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _d: 58 * gib)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _d: 58 * gib)
    tokens = 1024
    batch = {
        "input_ids": torch.zeros((1, tokens), dtype=torch.long),
        "use_cache": False,
        "cu_seq_lens_q": torch.tensor([0, tokens], dtype=torch.int32),
        "cu_seq_lens_k": torch.tensor([0, tokens], dtype=torch.int32),
        "max_length_q": tokens,
        "max_length_k": tokens,
    }
    for step in (0, 1):
        with controller.for_batch(batch, step):
            pass
        controller.on_step_end(None, None, None)
    with controller.for_batch(batch, 2):
        bypassed = sum(controller.policy_for_layer(layer, tokens) is SKIP_CHECKPOINT for layer in layers)
    assert bypassed == len(layers), f"Expected all {len(layers)} layers bypassed on bsz=1 varlen, got {bypassed}"


def test_cgroup_reclaimable_file_cache_restores_host_headroom(tmp_path, monkeypatch):
    limit = tmp_path / "memory.max"
    usage = tmp_path / "memory.current"
    stat = tmp_path / "memory.stat"
    gib = 1024**3
    limit.write_text(str(100 * gib))
    usage.write_text(str(90 * gib))
    # 70 GiB reclaimable file cache + 5 GiB non-reclaimable shmem + 15 GiB anon = 90 GiB usage -> 80 GiB free.
    stat.write_text(
        f"anon {15 * gib}\nshmem {5 * gib}\ninactive_file {30 * gib}\nactive_file {40 * gib}\nfile {75 * gib}\n"
    )
    monkeypatch.setattr(activation_offload, "_cgroup_memory_files", lambda: ((limit, usage),))
    monkeypatch.setattr(
        activation_offload.Path,
        "read_text",
        lambda self, _orig=activation_offload.Path.read_text: (
            f"MemAvailable: {200 * 1024 * 1024} kB\n" if str(self) == "/proc/meminfo" else _orig(self)
        ),
    )
    assert activation_offload._available_host_memory_bytes() == 80 * gib


def test_selective_controller_prices_sac_and_bypass_offload_specs():
    gate_up = [torch.empty(4096, 1, dtype=torch.bfloat16) for _ in range(4)]
    down = [torch.empty(1024, 1, dtype=torch.bfloat16) for _ in range(4)]
    tiers = tuple(((d,), (g,)) for d, g in zip(down, gate_up, strict=True))
    controller = SelectiveFrozenMMController(tiers)
    tokens = 1024
    # Without offload: 4 * down (8 MiB) + 4 * gate_up (32 MiB) = 40 MiB; budget=20 MiB saves all 4 down + 1 gate_up.
    plain = controller.layer_policies_for_budget(tokens, 20 * 1024**2)
    saved_gu_plain = sum(
        1
        for i, p in plain.items()
        if p(None, torch.ops.aten.mm.default, None, gate_up[i].t()) is CheckpointPolicy.MUST_SAVE
    )
    assert saved_gu_plain == 1
    # With sac_offload_spec=(3, 6 MiB): layers 0..2 gate_up (8 MiB each) cost 0 GPU bytes -> all 4 gate_up fit in 20 MiB!
    offloaded = controller.layer_policies_for_budget(tokens, 20 * 1024**2, sac_offload_spec=(3, 6 * 1024**2))
    saved_gu_off = sum(
        1
        for i, p in offloaded.items()
        if p(None, torch.ops.aten.mm.default, None, gate_up[i].t()) is CheckpointPolicy.MUST_SAVE
    )
    assert saved_gu_off == 4
    # With bypass_offload_spec=(3, 12 MiB) and full cost 20 MiB/layer: 3*8 + 20 = 44 MiB -> all 4 layers bypass!
    costs = (LayerMemoryCost(20 * 1024, 0),) * 4
    bypassed = controller.layer_policies_for_budget(
        tokens, 48 * 1024**2, layer_costs=costs, bypass_offload_spec=(3, 12 * 1024**2)
    )
    assert sum(1 for p in bypassed.values() if p is SKIP_CHECKPOINT) == 4


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
