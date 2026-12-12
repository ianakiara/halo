import copy
import json
import subprocess
import sys
from collections import Counter
from contextlib import ExitStack
from functools import partial
from inspect import signature
from types import MethodType, SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig
from peft.tuners.lora.layer import Linear as LoraLinear
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, set_checkpoint_early_stop
from transformers.models.muse_glimmer import modeling_muse_glimmer as hf
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig, MuseGlimmerTextConfig

from halo.entrypoints import muse_glimmer_sft
from halo.env import muse_glimmer_packed_token_limit
from halo.kernels import lora_addmm
from halo.kernels.centered_rmsnorm import fused_centered_rmsnorm
from halo.kernels.lora_philox import HAS_TRITON
from halo.kernels.rounded_swiglu import rounded_swiglu
from halo.models.families import muse_glimmer
from halo.models.selective_recompute import (
    SKIP_CHECKPOINT,
    LayerMemoryCost,
    build_frozen_mm_policy,
    install_layer_selective_recompute,
    install_selective_recompute,
)
from tests.common.models import (
    TINY_MUSE_GLIMMER_TEXT_CONFIG,
    TINY_MUSE_GLIMMER_VISION_CONFIG,
    TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
)
from tests.common.repo import REPO_ROOT


@pytest.fixture
def install_patches(monkeypatch):
    def install():
        stock_lora_forward = LoraLinear.forward
        for cls, field in (
            (hf.MuseGlimmerTextCenteredRMSNorm, "forward"),
            (hf.MuseGlimmerTextAttention, "forward"),
            (hf.MuseGlimmerTextMLP, "forward"),
            (hf.MuseGlimmerTextDecoderLayer, "__init__"),
            (hf.MuseGlimmerTextDecoderLayer, "forward"),
            (hf, "apply_rotary_pos_emb"),
            (hf.MuseGlimmerTextRotaryEmbedding, "forward"),
            (LoraLinear, "forward"),
        ):
            monkeypatch.setattr(cls, field, getattr(cls, field))
        muse_glimmer.apply_muse_glimmer_patches()
        return stock_lora_forward

    return install


@pytest.fixture
def lora_decoder(install_patches):
    install_patches()
    torch.manual_seed(57)
    config = MuseGlimmerTextConfig(**TINY_MUSE_GLIMMER_TEXT_CONFIG)
    config._attn_implementation = "eager"
    layer = hf.MuseGlimmerTextDecoderLayer(config, layer_idx=0).requires_grad_(False)
    _install_decoder_adapters(layer, rank=4, dropout=0.05)
    layer.gradient_checkpointing = True
    layer._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)
    return layer


def _install_decoder_adapters(layer, *, rank, dropout):
    adapters = LoraConfig(lora_dropout=dropout, init_lora_weights=False)
    for owner, projections in (
        (layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
        (layer.mlp, ("gate_proj", "up_proj", "down_proj")),
    ):
        for name in projections:
            setattr(owner, name, LoraLinear(getattr(owner, name), "default", adapters, r=rank, lora_alpha=2 * rank))


class _PackedGemmCounts(TorchDispatchMode):
    def __init__(self, weights):
        self.weights = {(w.data_ptr(), w.size(1), w.size(0)) for w in weights}
        self.counts = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        key = None
        if func is torch.ops.aten.mm.default:
            key = (args[1].data_ptr(), *args[1].shape)
        elif func is torch.ops.halo.packed_lora_projection.default:
            key = (args[1].data_ptr(), args[1].size(1), args[1].size(0))
        if key in self.weights:
            self.counts[key] += 1
        return func(*args, **(kwargs or {}))


def _run_lora_decoder(layer, x, cos, sin, dy, probe):
    torch.manual_seed(42)
    dropout_calls = []

    def record_dropout(name):
        def hook(_module, _inputs):
            dropout_calls.append((name, torch.get_rng_state()))

        return hook

    with ExitStack() as stack:
        for name, module in layer.named_modules():
            if isinstance(module, torch.nn.Dropout):
                assert module.p == 0.05
                stack.enter_context(module.register_forward_pre_hook(record_dropout(name)))
        stack.enter_context(probe)
        stack.enter_context(set_checkpoint_early_stop(False))
        out = layer(x, position_embeddings=(cos, sin))
        grads = torch.autograd.grad(out, (x, *(p for p in layer.parameters() if p.requires_grad)), dy)
    names, rng_states = zip(*dropout_calls, strict=True)
    return out, grads, names, rng_states, torch.get_rng_state()


@pytest.mark.parametrize("dtype,atol", [(torch.float32, 1e-5), (torch.bfloat16, 2e-2)])
def test_packed_lora_decoder_shares_storage_and_preserves_dropout(lora_decoder, dtype, atol):
    layer = lora_decoder.to(dtype)
    reference = copy.deepcopy(layer)
    parameters = dict(layer.named_parameters())
    groups = ((layer.self_attn, ("q_proj", "k_proj", "v_proj")), (layer.mlp, ("gate_proj", "up_proj")))
    packed_weights = []
    for owner, names in groups:
        weights = tuple(getattr(owner, name).base_layer.weight for name in names)
        width_bytes = sum(w.nbytes for w in weights)
        assert len({w.untyped_storage().data_ptr() for w in weights}) == len(weights)
        packed = muse_glimmer._pack_lora_projections(owner, names)
        assert packed.is_contiguous() and not packed.requires_grad
        start = pointer = packed.data_ptr()
        for weight in weights:
            assert weight.data_ptr() == pointer
            assert weight.untyped_storage().data_ptr() == start
            pointer += weight.nbytes
        assert pointer - start == packed.untyped_storage().nbytes() == width_bytes
        assert muse_glimmer._pack_lora_projections(owner, names).data_ptr() == start
        packed_weights.append(packed)

    assert dict(layer.named_buffers()).keys() == dict(reference.named_buffers()).keys()
    assert dict(layer.named_parameters()).keys() == parameters.keys()
    assert all(parameters[name] is p for name, p in layer.named_parameters())
    torch.testing.assert_close(layer.state_dict(), reference.state_dict(), atol=0, rtol=0)
    layer.load_state_dict(reference.state_dict())

    x = torch.randn(2, 7, layer.hidden_size, dtype=dtype, requires_grad=True)
    cos, sin = torch.randn(2, 1, 7, layer.config.head_dim, dtype=dtype)
    dy = torch.randn_like(x) / x.numel()
    stock_probe = _PackedGemmCounts(packed_weights)
    packed_probe = _PackedGemmCounts(packed_weights)
    expected = _run_lora_decoder(reference, x, cos, sin, dy, stock_probe)
    actual = _run_lora_decoder(layer, x, cos, sin, dy, packed_probe)
    assert not stock_probe.counts and list(packed_probe.counts.values()) == [2, 2]
    torch.testing.assert_close(actual[:2], expected[:2], atol=atol, rtol=max(1e-5, torch.finfo(dtype).eps))
    for actual_grad, expected_grad in zip(actual[1], expected[1], strict=True):
        got, want = actual_grad.float(), expected_grad.float()
        assert (got - want).norm() <= want.norm() * max(1e-5, 2 * torch.finfo(dtype).eps)
    assert actual[2] == expected[2] and len(actual[2]) == 14
    torch.testing.assert_close(actual[3:], expected[3:], atol=0, rtol=0)
    assert not torch.equal(actual[3][0], actual[3][1])

    selective = _PackedGemmCounts(packed_weights)
    policy = build_frozen_mm_policy(packed_weights)
    assert install_selective_recompute((layer,), lambda _tokens: policy) == 1
    cached = _run_lora_decoder(layer, x, cos, sin, dy, selective)
    assert layer.gradient_checkpointing is True and list(selective.counts.values()) == [1, 1]
    assert cached[2] == actual[2]
    torch.testing.assert_close((*cached[:2], *cached[3:]), (*actual[:2], *actual[3:]), atol=0, rtol=0)


@pytest.mark.parametrize(
    "mode",
    [
        "adapter_hook",
        "base_hook",
        "compiled_call",
        "compiling",
        "replaced_weight",
        "replaced_projection",
        "rebound",
        "long",
    ],
)
def test_packed_projections_fall_back_to_the_projection_modules(lora_decoder, monkeypatch, mode):
    attention = lora_decoder.self_attn
    names = ("q_proj", "k_proj", "v_proj")
    packed = muse_glimmer._pack_lora_projections(attention, names)
    assert packed is not None
    q = attention.q_proj
    events = []
    with ExitStack() as stack:
        if mode in ("adapter_hook", "base_hook"):
            module = q if mode == "adapter_hook" else q.base_layer
            stack.enter_context(module.register_forward_hook(lambda _module, _args, out: events.append(True) or out))
        elif mode == "compiled_call":

            def compiled(x):
                events.append(True)
                return q.forward(x)

            q._compiled_call_impl = compiled
        elif mode == "compiling":
            monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        elif mode == "replaced_weight":
            q.base_layer.weight = torch.nn.Parameter(q.base_layer.weight.detach().clone(), requires_grad=False)
        elif mode == "replaced_projection":
            attention.q_proj = copy.deepcopy(q)
        elif mode == "rebound":
            q.base_layer.weight.data = q.base_layer.weight.detach().clone()

        x = torch.randn(1, muse_glimmer_packed_token_limit() if mode == "long" else 5, q.in_features)
        assert muse_glimmer._packed_projection_outputs(attention, names, x) is None
        # Check at the attention call site that the guard still invokes the original modules.
        if mode != "long":
            with _PackedGemmCounts((packed,)) as probe:
                attention(x)
            assert not probe.counts
    assert len(events) == int(mode in ("adapter_hook", "base_hook", "compiled_call"))


def test_selective_recompute_budget_prices_live_packed_shapes(lora_decoder, monkeypatch):
    layer = lora_decoder
    qkv = muse_glimmer._pack_lora_projections(layer.self_attn, ("q_proj", "k_proj", "v_proj"))
    gate_up = muse_glimmer._pack_lora_projections(layer.mlp, ("gate_proj", "up_proj"))
    tiers = muse_glimmer._projection_tiers(layer, qkv, gate_up)
    assert qkv is tiers[0][-1] and gate_up is tiers[1][-1]
    assert [[w.dim() for w in tier] for tier in tiers] == [[2, 2], [2, 2], [2]]
    checkpointing = muse_glimmer._MuseGlimmerSelectiveRecompute((layer,), (tiers,), torch.device("cuda:0"))
    saved, recompute = CheckpointPolicy.MUST_SAVE, CheckpointPolicy.PREFER_RECOMPUTE
    tokens = 8192
    cost1, cost2, cost3 = (sum(w.size(0) * w.element_size() for w in tier) * tokens for tier in tiers)
    ids = {"input_ids": torch.zeros((2, tokens // 2), dtype=torch.long)}
    margin = muse_glimmer._PROJECTION_MEMORY_MARGIN
    total, peak = 96 * 1024**3, 60 * 1024**3
    headroom, allocated, recorded_peak = 0, peak - margin, peak
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _device: recorded_peak)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _device: allocated)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device: peak)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (margin + headroom, total))

    for step in (0, 1):
        with checkpointing.for_batch(ids, step):
            assert checkpointing.policy_for_layer(layer, tokens) is None
        checkpointing.on_step_end(None, None, None)
    recorded_peak = allocated
    for headroom, verdicts in (
        (cost3 - 1, None),
        (cost1 - 1, [recompute, recompute, saved]),
        (cost1, [saved, recompute, recompute]),
        (cost1 + cost2, [saved, saved, recompute]),
        (cost1 + cost2 + cost3, [saved] * 3),
    ):
        with checkpointing.for_batch(ids, 2):
            policy = checkpointing.policy_for_layer(layer, tokens)
            if verdicts is None:
                assert policy is None
                continue
            assert checkpointing.policy_for_layer(layer, tokens - 1) is None
            for tier, verdict in zip(tiers, verdicts, strict=True):
                assert all(policy(None, torch.ops.aten.mm.default, None, w.t()) is verdict for w in tier)
        assert checkpointing.policy_for_layer(layer, tokens) is None
    allocated += headroom
    with checkpointing.for_batch(ids, 3):
        assert checkpointing.policy_for_layer(layer, tokens) is None
    assert layer.gradient_checkpointing is True


def _planned_verdicts(layer, tiers, shape, total, monkeypatch):
    """The plan the selective planner makes at ``shape`` on a ``total``-byte device: one verdict per tier weight, or
    None for no plan."""
    margin, peak = muse_glimmer._PROJECTION_MEMORY_MARGIN, 60 * 1024**3
    marks = {"peak": peak}
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _device: marks["peak"])
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _device: marks["peak"])
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _device: peak - margin)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device: peak)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (total, total))
    planner = muse_glimmer._MuseGlimmerSelectiveRecompute((layer,), (tiers,), torch.device("cuda:0"))
    ids, tokens = {"input_ids": torch.zeros(shape, dtype=torch.long)}, shape[0] * shape[1]
    for step in (0, 1):
        with planner.for_batch(ids, step):
            pass
        planner.on_step_end(None, None, None)
    marks["peak"] = peak - margin
    with planner.for_batch(ids, 2):
        policy = planner.policy_for_layer(layer, tokens)
        if policy is None:
            return None
        return tuple(policy(None, torch.ops.aten.mm.default, None, w.t()) for tier in tiers for w in tier)


# The opt-meta row's seven scored points (batch, sequence), then a head-only long point under the offload cutoff.
@pytest.mark.parametrize(
    "shape",
    [(1, 1024), (8, 1024), (1, 2048), (5, 2048), (1, 4096), (2, 4096), (1, 8192), (1, 16384)],
    ids=lambda shape: f"{shape[1]}x{shape[0]}",
)
def test_the_long_reserve_keeps_every_scored_plan_and_lowers_only_the_long_cap(lora_decoder, monkeypatch, shape):
    layer = lora_decoder
    qkv = muse_glimmer._pack_lora_projections(layer.self_attn, ("q_proj", "k_proj", "v_proj"))
    gate_up = muse_glimmer._pack_lora_projections(layer.mlp, ("gate_proj", "up_proj"))
    tiers = muse_glimmer._projection_tiers(layer, qkv, gate_up)
    tokens = shape[0] * shape[1]
    cost1, cost2, _ = (sum(w.size(0) * w.element_size() for w in tier) * tokens for tier in tiers)
    # The plain reserve binds, leaving the first two tiers' bytes to save.
    reserve = muse_glimmer.muse_glimmer_device_reserve_bytes()
    total = 60 * 1024**3 + muse_glimmer._PROJECTION_MEMORY_MARGIN + reserve + cost1 + cost2
    monkeypatch.setenv("HALO_MUSE_GLIMMER_LONG_DEVICE_RESERVE_MIB", "0")
    before = _planned_verdicts(layer, tiers, shape, total, monkeypatch)
    monkeypatch.delenv("HALO_MUSE_GLIMMER_LONG_DEVICE_RESERVE_MIB")
    after = _planned_verdicts(layer, tiers, shape, total, monkeypatch)
    saved, recompute = CheckpointPolicy.MUST_SAVE, CheckpointPolicy.PREFER_RECOMPUTE
    assert before == (saved,) * 4 + (recompute,)
    assert muse_glimmer.muse_glimmer_long_device_reserve_bytes() > reserve + cost1 + cost2
    # Byte for byte the same plan below the long tier; past it, the long reserve leaves no budget at all.
    assert after == (before if tokens < 16 * 1024 else None)


@pytest.mark.parametrize(
    "capability, segments, replays",
    [
        ((12, 0), (4096,), True),
        ((12, 0), (1001, 3095), False),
        ((12, 1), (1001, 3095), True),
        ((10, 0), (1001, 3095), True),
    ],
    ids=["sm120-one-segment", "sm120-two-segments", "sm121-two-segments", "sm100-two-segments"],
)
def test_the_planner_offers_the_fa4_replay_only_where_the_varlen_kernel_runs(
    lora_decoder, monkeypatch, capability, segments, replays
):
    layer = lora_decoder
    qkv = muse_glimmer._pack_lora_projections(layer.self_attn, ("q_proj", "k_proj", "v_proj"))
    gate_up = muse_glimmer._pack_lora_projections(layer.mlp, ("gate_proj", "up_proj"))
    tiers = muse_glimmer._projection_tiers(layer, qkv, gate_up)
    margin, peak = muse_glimmer._PROJECTION_MEMORY_MARGIN, 60 * 1024**3
    marks = {"peak": peak}
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _device: marks["peak"])
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _device: marks["peak"])
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _device: peak - margin)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device: peak)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (80 * 1024**3, 80 * 1024**3))
    planner = muse_glimmer._MuseGlimmerSelectiveRecompute((layer,), (tiers,), torch.device("cuda:0"))
    controller_type, offered = type(planner._controller), []
    plan = controller_type.layer_policies_for_budget

    def recording_plan(self, *args, **kwargs):
        offered.append(kwargs["allow_saved_ops"])
        return plan(self, *args, **kwargs)

    monkeypatch.setattr(controller_type, "layer_policies_for_budget", recording_plan)
    cu = torch.tensor((0, *segments)).cumsum(0).to(torch.int32)
    longest = max(segments)
    inputs = {
        "input_ids": torch.zeros((1, sum(segments)), dtype=torch.long),
        "use_cache": False,
        **{"cu_seq_lens_q": cu, "cu_seq_lens_k": cu, "max_length_q": longest, "max_length_k": longest},
    }
    for step in (0, 1):
        with planner.for_batch(inputs, step):
            pass
        planner.on_step_end(None, None, None)
    marks["peak"] = peak - margin
    with planner.for_batch(inputs, 2):
        pass
    assert offered == [replays]


@pytest.mark.parametrize("layer_idx, bytes_per_token", [(0, 280444), (3, 279855)])
def test_full_layer_cost_accounts_for_release_shapes_and_packed_lora_weights(
    install_patches, layer_idx, bytes_per_token
):
    install_patches()
    text = json.loads((REPO_ROOT / "tests/common/muse_glimmer_release_config.json").read_text())["text_config"]
    config = MuseGlimmerTextConfig(**text)
    config._attn_implementation = "flash_attention_4"
    with torch.device("meta"):
        layer = hf.MuseGlimmerTextDecoderLayer(config, layer_idx=layer_idx).bfloat16().requires_grad_(False)
        _install_decoder_adapters(layer, rank=64, dropout=0.0)
        layer.bfloat16()
        qkv = torch.empty((4608, 6656), dtype=torch.bfloat16)
        gate_up = torch.empty((39936, 6656), dtype=torch.bfloat16)
    assert muse_glimmer._full_layer_memory_cost(layer, qkv, gate_up) == LayerMemoryCost(bytes_per_token, 4898816)
    with torch.device("meta"):
        drop_layer = hf.MuseGlimmerTextDecoderLayer(config, layer_idx=layer_idx).bfloat16().requires_grad_(False)
        _install_decoder_adapters(drop_layer, rank=64, dropout=0.05)
        drop_layer.bfloat16()
    drop_cost = muse_glimmer._full_layer_memory_cost(drop_layer, qkv, gate_up)
    # Fused Philox dropout saves 0 bytes of dropout masks when Triton is available; fallback prices 3 B/elem.
    if HAS_TRITON:
        assert drop_cost == LayerMemoryCost(bytes_per_token, 0)
    else:
        assert drop_cost is not None and drop_cost.fixed_bytes == 0 and drop_cost.bytes_per_token > bytes_per_token
    layer.self_attn.attention_dropout = 0.01
    assert muse_glimmer._full_layer_memory_cost(layer, qkv, gate_up) is None


@pytest.mark.parametrize("dtype, bits", [(torch.float32, torch.int32), (torch.bfloat16, torch.int16)])
def test_glimmer_layer_bypass_matches_checkpoint_bits(lora_decoder, dtype, bits):
    layer = lora_decoder.to(dtype=dtype)
    for module in layer.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    assert muse_glimmer._pack_lora_projections(layer.self_attn, ("q_proj", "k_proj", "v_proj")) is not None
    assert muse_glimmer._pack_lora_projections(layer.mlp, ("gate_proj", "up_proj")) is not None
    x = torch.randn(2, 7, layer.hidden_size, dtype=dtype, requires_grad=True)
    dy = torch.randn_like(x)
    theta = torch.randn(2, 7, layer.self_attn.head_dim, dtype=dtype)
    inputs = (x, *(p for p in layer.parameters() if p.requires_grad))

    def run():
        out = layer(x, position_embeddings=(theta.cos(), theta.sin()))
        grads = torch.autograd.grad(out, inputs, dy)
        return tuple(t.contiguous().view(bits) for t in (out, *grads))

    expected = run()
    assert install_layer_selective_recompute(
        (layer,), lambda _layer, tokens: SKIP_CHECKPOINT if tokens == 14 else None
    )
    torch.testing.assert_close(run(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("dropout_p", [0.0, 0.05])
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_packed_lora_fused_backward_dx_matches_stock(install_patches, monkeypatch, dropout_p, batch_size, dtype):
    install_patches()
    torch.manual_seed(61)
    config = MuseGlimmerTextConfig(**TINY_MUSE_GLIMMER_TEXT_CONFIG)
    config._attn_implementation = "eager"
    layer = hf.MuseGlimmerTextDecoderLayer(config, layer_idx=0).requires_grad_(False)
    adapters = LoraConfig(lora_dropout=dropout_p, init_lora_weights=False)
    for owner, projections in (
        (layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
        (layer.mlp, ("gate_proj", "up_proj", "down_proj")),
    ):
        for name in projections:
            setattr(owner, name, LoraLinear(getattr(owner, name), "default", adapters, r=4, lora_alpha=8))
    layer.gradient_checkpointing = True
    layer._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)
    layer.to(dtype)
    reference = copy.deepcopy(layer)
    qkv = muse_glimmer._pack_lora_projections(layer.self_attn, ("q_proj", "k_proj", "v_proj"))
    gate_up = muse_glimmer._pack_lora_projections(layer.mlp, ("gate_proj", "up_proj"))
    assert qkv is not None and gate_up is not None

    x = torch.randn(batch_size, 7, layer.hidden_size, dtype=dtype, requires_grad=True)
    cos, sin = torch.randn(2, batch_size, 7, layer.config.head_dim, dtype=dtype)
    dy = torch.randn_like(x) / x.numel()
    packed_linear = muse_glimmer.packed_lora_linear
    fused = set()

    def record_packed(*args, **kwargs):
        outputs = packed_linear(*args, **kwargs)
        if outputs is not None:
            fused.add((len(outputs), type(outputs[0].grad_fn).__name__))
        return outputs

    monkeypatch.setattr(muse_glimmer, "packed_lora_linear", record_packed)

    torch.manual_seed(99)
    ref_out = reference(x, position_embeddings=(cos, sin))
    ref_grads = torch.autograd.grad(ref_out, (x, *(p for p in reference.parameters() if p.requires_grad)), dy)
    ref_rng = torch.get_rng_state()

    torch.manual_seed(99)
    act_out = layer(x, position_embeddings=(cos, sin))
    act_grads = torch.autograd.grad(act_out, (x, *(p for p in layer.parameters() if p.requires_grad)), dy)
    act_rng = torch.get_rng_state()

    expected_backward = "_PackedLoRALinearWithHBackward" if dropout_p else "_PackedLoRALinearFusedABackward"
    assert fused == {(2, expected_backward), (3, expected_backward)}
    eps = torch.finfo(dtype).eps
    out_atol = 1e-5 if dtype == torch.float32 else 2e-2
    grad_scale = 20.0 if dtype == torch.float32 else 3.0
    grad_atol = 1e-5 if dtype == torch.float32 else 1e-4
    torch.testing.assert_close(act_out, ref_out, atol=out_atol, rtol=max(1e-5, eps))
    for got, want in zip(act_grads, ref_grads, strict=True):
        assert (got.float() - want.float()).norm() <= want.float().norm() * grad_scale * eps + grad_atol
    assert torch.equal(act_rng, ref_rng)


@pytest.mark.parametrize("dropout_p, trainable", [(0.0, "lora_A"), (0.05, "lora_B")])
def test_packed_lora_frozen_input_preserves_trainable_adapter_gradients(lora_decoder, dropout_p, trainable):
    owner = lora_decoder.mlp
    names = ("gate_proj", "up_proj")
    adapters = tuple(getattr(owner, name) for name in names)
    parameters = []
    for adapter in adapters:
        adapter.lora_dropout.default.p = dropout_p
        adapter.requires_grad_(False)
        parameter = getattr(adapter, trainable).default.weight.requires_grad_()
        parameters.append(parameter)
    x = torch.randn(1, 5, owner.hidden_size)
    torch.manual_seed(74)
    expected = tuple(adapter(x) for adapter in adapters)
    expected_grads = torch.autograd.grad(sum(t.square().sum() for t in expected), parameters)
    assert muse_glimmer._pack_lora_projections(owner, names) is not None
    torch.manual_seed(74)
    actual = muse_glimmer._packed_projection_outputs(owner, names, x)
    expected_backward = "_PackedLoRALinearWithHBackward" if dropout_p else "_PackedLoRALinearFusedABackward"
    assert all(type(t.grad_fn).__name__ == expected_backward for t in actual)
    actual_grads = torch.autograd.grad(sum(t.square().sum() for t in actual), parameters)
    torch.testing.assert_close(actual, expected)
    # The packed and stock GEMMs sum in different orders, and these float32 gradients cancel terms near 1e3 down to
    # single digits, so judge them against their own scale: both paths sit ~3e-7 of it from a float64 reference.
    for got, want in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(got, want, rtol=1.3e-6, atol=1e-6 * want.abs().max().item())


def test_packed_lora_reads_restored_a_and_falls_back_for_fp32_adapters(lora_decoder):
    attention = lora_decoder.self_attn.to(torch.bfloat16)
    names = ("q_proj", "k_proj", "v_proj")
    modules = tuple(getattr(attention, name) for name in names)
    for module in modules:
        module.lora_dropout.default.p = 0.0
    x = torch.randn(1, 5, attention.q_proj.in_features, dtype=torch.bfloat16)
    packed = muse_glimmer._pack_lora_projections(attention, names)
    assert packed is not None
    before = muse_glimmer._packed_projection_outputs(attention, names, x)
    weight = attention.q_proj.lora_A.default.weight
    version = weight._version
    weight.data.copy_(torch.zeros_like(weight))
    assert weight._version == version
    restored = muse_glimmer._packed_projection_outputs(attention, names, x)
    assert not torch.equal(restored[0], before[0])
    torch.testing.assert_close(restored, tuple(module(x) for module in modules))

    for module in modules:
        module.lora_A.float()
        module.lora_B.float()
    adapters = tuple((module, "default") for module in modules)
    assert lora_addmm.packed_lora_linear(x, packed, adapters, split_outputs=True) is None
    actual = muse_glimmer._packed_projection_outputs(attention, names, x)
    torch.testing.assert_close(actual, tuple(module(x) for module in modules))


def test_direct_fa4_metadata_defers_masks_and_nonzero_position_restarts():
    shape = (1, 6)
    cu = torch.tensor([0, 3, 6], dtype=torch.int32)
    metadata = {"cu_seq_lens_q": cu, "cu_seq_lens_k": cu, "max_length_q": 3, "max_length_k": 3}
    route = muse_glimmer._fa4_sequence_metadata
    assert route(shape, torch.tensor([[0, 1, 1, 1, 1, 1]]), metadata) is None
    assert route(shape, None, {**metadata, "max_length_k": None}) is None
    assert route(shape, None, {"position_ids": torch.tensor([[1, 2, 3, 1, 2, 3]])}) is None
    assert route(shape, None, {"position_ids": torch.arange(1, 7).unsqueeze(0)}) == (None, None, 6, 6)
    assert route(shape, None, metadata) == (cu, cu, 3, 3)


def _fake_fa4(calls, call_kwargs):
    """FA4 on CPU for the direct path: fp32 softmax attention per segment (GQA, bottom-right causal, left window; a
    query row that sees no key gives zeros, as FA4's does), each call recorded as ``(kind, shape or bounds)`` in
    ``calls`` and its keyword arguments in ``call_kwargs``."""

    def attend(q, k, v, softmax_scale, causal, window_size):
        group = q.size(1) // k.size(1)
        k, v = (t.float().repeat_interleave(group, 1) for t in (k, v))
        scores = torch.einsum("qhd,khd->hqk", q.float(), k) * softmax_scale
        rows = torch.arange(q.size(0)).unsqueeze(1) + (k.size(0) - q.size(0))
        cols = torch.arange(k.size(0)).unsqueeze(0)
        allowed = (cols <= rows) if causal else torch.ones_like(scores[0], dtype=torch.bool)
        if window_size is not None:
            allowed = allowed & (cols >= rows - window_size[0])
        weights = scores.masked_fill(~allowed, float("-inf")).softmax(-1).masked_fill(~allowed, 0.0)
        return torch.einsum("hqk,khd->qhd", weights, v).to(q.dtype)

    def flash_attn_func(q, k, v, **kwargs):
        calls.append(("dense", tuple(q.shape)))
        call_kwargs.append(kwargs)
        scale, causal, window = kwargs["softmax_scale"], kwargs["causal"], kwargs.get("window_size")
        return torch.stack([attend(*row, scale, causal, window) for row in zip(q, k, v, strict=True)]), None

    def flash_attn_varlen_func(q, k, v, **kwargs):
        calls.append(("varlen", tuple(kwargs["cu_seqlens_q"].tolist())))
        call_kwargs.append(kwargs)
        bq, bk = kwargs["cu_seqlens_q"].tolist(), kwargs["cu_seqlens_k"].tolist()
        scale, causal, window = kwargs["softmax_scale"], kwargs["causal"], kwargs.get("window_size")
        segments = zip(bq[:-1], bq[1:], bk[:-1], bk[1:], strict=True)
        return torch.cat([attend(q[a:b], k[c:d], v[c:d], scale, causal, window) for a, b, c, d in segments]), None

    return SimpleNamespace(flash_attn_func=flash_attn_func, flash_attn_varlen_func=flash_attn_varlen_func)


def _direct_fa4(monkeypatch, capability, layer_idx, shape, segments=None, deterministic=None, key_segments=None):
    """The direct FA4 path of a tiny attention layer on CPU, the device reporting ``capability``: a one-row varlen
    batch of ``segments`` (keys split by ``key_segments`` when given) or, with none, a dense ``shape`` batch. Returns
    the output, the q/k/v projection gradients, the FA4 calls and their keyword arguments."""
    calls, call_kwargs = [], []
    monkeypatch.setattr(muse_glimmer, "_load_fa4", lambda: _fake_fa4(calls, call_kwargs))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    config = MuseGlimmerTextConfig(**TINY_MUSE_GLIMMER_TEXT_CONFIG)
    config._attn_implementation = "flash_attention_4"
    attention = hf.MuseGlimmerTextAttention(config, layer_idx=layer_idx)
    generator = torch.Generator().manual_seed(7)
    widths = (config.num_attention_heads, config.num_key_value_heads, config.num_key_value_heads)
    projections = [
        torch.randn(*shape, n * config.head_dim, generator=generator).bfloat16().requires_grad_() for n in widths
    ]
    kwargs = {}
    if segments is not None:
        key_segments = segments if key_segments is None else key_segments
        kwargs = {
            "cu_seq_lens_q": torch.tensor((0, *segments)).cumsum(0).to(torch.int32),
            "cu_seq_lens_k": torch.tensor((0, *key_segments)).cumsum(0).to(torch.int32),
            "max_length_q": max(segments),
            "max_length_k": max(key_segments),
        }
    if deterministic is not None:
        kwargs["deterministic"] = deterministic
    hidden = SimpleNamespace(shape=torch.Size((*shape, config.hidden_size)), is_cuda=True)
    output, _ = muse_glimmer._run_fa4_direct(attention, *projections, hidden, None, None, kwargs)
    output.backward(torch.randn(output.shape, generator=generator).bfloat16())
    return output, tuple(p.grad for p in projections), calls, call_kwargs


@pytest.mark.parametrize("layer_idx", [0, 3], ids=["sliding", "full"])
@pytest.mark.parametrize(
    "segments",
    [(64,), (30, 34), (1, 63), (16, 16, 32), (13, 0, 51), (9, 23, 5, 27)],
    ids=lambda segments: "+".join(map(str, segments)),
)
def test_sm120_runs_each_segment_of_a_varlen_batch_as_its_own_dense_fa4_call(monkeypatch, layer_idx, segments):
    shape = (1, sum(segments))
    output, grads, calls, _ = _direct_fa4(monkeypatch, (12, 0), layer_idx, shape, segments)
    stock_output, stock_grads, stock_calls, _ = _direct_fa4(monkeypatch, (10, 0), layer_idx, shape, segments)
    bounds = tuple(torch.tensor((0, *segments)).cumsum(0).tolist())
    assert stock_calls == [("varlen", bounds)]
    heads, dim = TINY_MUSE_GLIMMER_TEXT_CONFIG["num_attention_heads"], TINY_MUSE_GLIMMER_TEXT_CONFIG["head_dim"]
    expected = stock_calls if len(segments) == 1 else [("dense", (1, n, heads, dim)) for n in segments if n]
    assert calls == expected
    torch.testing.assert_close(output, stock_output, atol=0, rtol=0)
    for grad, stock_grad in zip(grads, stock_grads, strict=True):
        torch.testing.assert_close(grad, stock_grad, atol=0, rtol=0)


@pytest.mark.parametrize(
    "segments", [(30, 34), (1, 63), (9, 23, 5, 27)], ids=lambda segments: "+".join(map(str, segments))
)
def test_sm120_runs_unaligned_gqa_segments_per_segment_ahead_of_the_per_doc_sdpa(monkeypatch, segments):
    """A CUDA tensor on SM120 also passes ``_is_sm120_plus``: unaligned multi-doc GQA still runs per segment there,
    while the other SM120+ devices keep the per-doc SDPA route (no FA4 call)."""
    monkeypatch.setattr(muse_glimmer, "_is_sm120_plus", lambda _device: True)
    config = TINY_MUSE_GLIMMER_TEXT_CONFIG
    assert config["num_key_value_heads"] < config["num_attention_heads"]
    _, _, calls, _ = _direct_fa4(monkeypatch, (12, 0), 0, (1, sum(segments)), segments)
    assert calls == [("dense", (1, n, config["num_attention_heads"], config["head_dim"])) for n in segments if n]
    _, _, other_calls, _ = _direct_fa4(monkeypatch, (12, 1), 0, (1, sum(segments)), segments)
    assert other_calls == []


def test_sm120_keeps_a_dense_batch_on_one_fa4_call(monkeypatch):
    _, _, calls, _ = _direct_fa4(monkeypatch, (12, 0), 0, (2, 32))
    config = TINY_MUSE_GLIMMER_TEXT_CONFIG
    assert calls == [("dense", (2, 32, config["num_attention_heads"], config["head_dim"]))]


@pytest.mark.parametrize("capability", [(12, 1), (10, 0)])
def test_only_sm120_runs_a_multi_segment_batch_per_segment(monkeypatch, capability):
    _, _, calls, _ = _direct_fa4(monkeypatch, capability, 0, (1, 64), (30, 34))
    assert calls == [("varlen", (0, 30, 64))]


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("layer_idx", [0, 3], ids=["sliding", "full"])
def test_each_segment_call_takes_the_varlen_calls_keyword_arguments(monkeypatch, layer_idx, deterministic):
    _, _, _, segment_kwargs = _direct_fa4(monkeypatch, (12, 0), layer_idx, (1, 64), (30, 34), deterministic)
    _, _, _, (varlen_kwargs,) = _direct_fa4(monkeypatch, (10, 0), layer_idx, (1, 64), (30, 34), deterministic)
    bounds = {"cu_seqlens_q", "cu_seqlens_k", "max_seqlen_q", "max_seqlen_k"}
    assert varlen_kwargs.keys() >= bounds
    assert (varlen_kwargs["max_seqlen_q"], varlen_kwargs["max_seqlen_k"]) == (34, 34)
    expected = {key: value for key, value in varlen_kwargs.items() if key not in bounds}
    assert expected["deterministic"] is deterministic
    assert ("window_size" in expected) == (layer_idx == 0)
    assert segment_kwargs == [expected, expected]


@pytest.mark.parametrize("layer_idx", [0, 3], ids=["sliding", "full"])
def test_sm120_slices_keys_by_their_own_bounds_on_the_direct_path(monkeypatch, layer_idx):
    output, grads, calls, _ = _direct_fa4(monkeypatch, (12, 0), layer_idx, (1, 64), (30, 34), key_segments=(34, 30))
    stock_output, stock_grads, (stock_call,), (stock_kwargs,) = _direct_fa4(
        monkeypatch, (10, 0), layer_idx, (1, 64), (30, 34), key_segments=(34, 30)
    )
    assert stock_call == ("varlen", (0, 30, 64)) and stock_kwargs["cu_seqlens_k"].tolist() == [0, 34, 64]
    assert [call[0] for call in calls] == ["dense", "dense"]
    torch.testing.assert_close(output, stock_output, atol=0, rtol=0)
    for grad, stock_grad in zip(grads, stock_grads, strict=True):
        torch.testing.assert_close(grad, stock_grad, atol=0, rtol=0)


def test_the_per_segment_route_slices_query_and_key_bounds_apart_and_skips_empty_query_segments():
    calls = []

    def flash_attn_func(q, k, v, **kwargs):
        calls.append((q.flatten().tolist()[::2], k.flatten().tolist(), v.flatten().tolist(), kwargs))
        return q * 2, None

    q = torch.arange(10.0).view(10, 1, 1).expand(10, 2, 1)
    k = torch.arange(12.0).view(12, 1, 1)
    cu_q, cu_k = torch.tensor([0, 3, 3, 8, 10]), torch.tensor([0, 5, 9, 9, 12])
    flash_kwargs = {"softmax_scale": 0.5, "causal": True, "deterministic": True, "window_size": (2, 2)}
    output = muse_glimmer._run_fa4_per_segment(
        SimpleNamespace(flash_attn_func=flash_attn_func), q, k, k + 100, cu_q, cu_k, flash_kwargs
    )
    # The empty query segment makes no call; an empty key segment still reaches FA4, as it does in the varlen call.
    assert [call[:3] for call in calls] == [
        ([0.0, 1.0, 2.0], [0.0, 1.0, 2.0, 3.0, 4.0], [100.0, 101.0, 102.0, 103.0, 104.0]),
        ([3.0, 4.0, 5.0, 6.0, 7.0], [], []),
        ([8.0, 9.0], [9.0, 10.0, 11.0], [109.0, 110.0, 111.0]),
    ]
    assert all(call[3] == flash_kwargs for call in calls)
    torch.testing.assert_close(output, q * 2, atol=0, rtol=0)


def test_rope_cache_requires_zero_based_positions_and_no_kv_cache(install_patches, monkeypatch):
    config = MuseGlimmerTextConfig(**TINY_MUSE_GLIMMER_TEXT_CONFIG)
    rotary = hf.MuseGlimmerTextRotaryEmbedding(config)
    x = torch.zeros(1, 6, config.hidden_size)
    zero = torch.arange(6).unsqueeze(0)
    offset = zero + 5
    expected = rotary(x, offset)
    install_patches()
    checkpointing = muse_glimmer._MuseGlimmerSelectiveRecompute((), (), torch.device("cuda:0"))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _device: 0)
    inputs = {"input_ids": zero, "use_cache": False}
    with checkpointing.for_batch({**inputs, "past_key_values": object()}, 0):
        rotary(x, zero)
        assert not hasattr(rotary, "_halo_rope_cache")
    with checkpointing.for_batch(inputs, 0):
        first = rotary(x, zero)
        assert rotary(x, zero) is first
        torch.testing.assert_close(rotary(x, offset), expected, atol=0, rtol=0)


@pytest.mark.parametrize("norm_call", ["standard", "pre_hook", "post_hook", "post_override", "post_compiled"])
def test_decoder_residual_path_preserves_checkpointing_and_norm_calls(install_patches, norm_call):
    torch.manual_seed(42)
    config = MuseGlimmerTextConfig(**TINY_MUSE_GLIMMER_TEXT_CONFIG)
    config._attn_implementation = "eager"
    layer = hf.MuseGlimmerTextDecoderLayer(config, layer_idx=0)
    x = torch.randn(2, 5, config.hidden_size, requires_grad=True)
    cos, sin = torch.randn(2, 2, 5, config.head_dim)
    grad = torch.randn_like(x)
    inputs = (x, *layer.parameters())
    pre, post = layer.pre_feedforward_layernorm, layer.post_feedforward_layernorm
    if norm_call in ("pre_hook", "post_hook"):
        norm = pre if norm_call == "pre_hook" else post
        norm.register_forward_hook(lambda _module, _args, y: y * 0.5)
    elif norm_call in ("post_override", "post_compiled"):
        forward = post.forward

        def scaled_norm(x):
            return forward(x) * 0.5

        if norm_call == "post_override":
            post.forward = scaled_norm
        else:
            post._compiled_call_impl = scaled_norm

    expected = layer(x, position_embeddings=(cos, sin))
    expected_grads = torch.autograd.grad(expected, inputs, grad)
    stock_signature = signature(hf.apply_rotary_pos_emb)
    install_patches()
    assert signature(hf.apply_rotary_pos_emb) == stock_signature

    layer.gradient_checkpointing = True
    layer._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)
    calls = []
    with layer.self_attn.register_forward_pre_hook(lambda *_args: calls.append(True)):
        actual = layer(x, position_embeddings=(cos, sin))
        actual_grads = torch.autograd.grad(actual, inputs, grad)
    assert len(calls) == 2
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual_grads, expected_grads, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("layout", ["contiguous", "rows", "columns"])
def test_post_norm_residual_keeps_rounding_and_gradients(dtype, layout):
    rng = torch.Generator().manual_seed(35)
    x, residual, grad = (torch.randn(7, 64, generator=rng).to(dtype) for _ in range(3))
    if layout == "rows":
        x, residual, grad = x[::2], residual[::2], grad[::2]
    elif layout == "columns":
        residual = residual.t().contiguous().t()
    x[0, 4] = torch.nan
    inputs = x.requires_grad_(), residual.requires_grad_()
    norm = hf.MuseGlimmerTextCenteredRMSNorm(x.size(-1), 1e-6).to(dtype)
    torch.nn.init.normal_(norm.weight, generator=rng)
    actual = fused_centered_rmsnorm(x, norm.weight, norm.eps, residual=residual)
    expected = residual + norm(x)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (*inputs, norm.weight), grad),
        torch.autograd.grad(expected, (*inputs, norm.weight), grad),
        atol=0,
        rtol=0,
        equal_nan=True,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("eps", [1e-5, 1e-8])
@pytest.mark.parametrize("trainable", [False, True])
@pytest.mark.parametrize("layout", ["contiguous", "rows", "columns"])
def test_centered_norm_matches_upstream(dtype, eps, trainable, layout):
    width = 6656
    rng = torch.Generator().manual_seed(29)
    data = torch.randn(6, width, generator=rng)
    if layout == "columns":
        data[0, 4] = float("nan")
    x = data.to(dtype)
    if layout == "rows":
        x = x[::2]
    elif layout == "columns":
        x = x.t().contiguous().t()
    x.requires_grad_()
    norm = hf.MuseGlimmerTextCenteredRMSNorm(width, eps).to(dtype)
    norm.weight = torch.nn.Parameter(torch.randn(width, generator=rng).to(dtype), requires_grad=trainable)
    grad = torch.randn(x.shape, generator=rng).to(dtype)
    inputs = (x, norm.weight) if trainable else (x,)
    stock = muse_glimmer._CENTERED_FORWARD(norm, x)
    actual = fused_centered_rmsnorm(x, norm.weight, eps)
    if layout == "columns":
        assert actual[0].isnan().all()
    assert actual[1:].isfinite().all()
    torch.testing.assert_close(actual, stock, atol=0, rtol=0, equal_nan=True)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, grad),
        torch.autograd.grad(stock, inputs, grad),
        atol=0,
        rtol=0,
        equal_nan=True,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("width", [128, 6656])
def test_weightless_norm_uses_the_upstream_fp32_power(install_patches, dtype, width):
    install_patches()
    eps = 1e-5
    x = torch.randn((2, 3, 4, width), generator=torch.Generator().manual_seed(17)).to(dtype).transpose(1, 2)
    x.requires_grad_()
    xf = x.float()
    stock = (xf * (xf.square().mean(-1, keepdim=True) + eps).pow(-0.5)).to(dtype)
    actual = hf.MuseGlimmerRMSNorm(eps=eps, with_scale=False)(x)
    grad = x.detach() * 0.75
    stock_grad = torch.autograd.grad(stock, x, grad)
    torch.testing.assert_close(actual, stock, atol=0, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(actual, x, grad), stock_grad, atol=0, rtol=0)
    native = F.rms_norm(x, (width,), None, eps)
    tolerance = max(2e-6, torch.finfo(dtype).eps)
    torch.testing.assert_close(native, stock, atol=2e-6, rtol=tolerance)
    torch.testing.assert_close(torch.autograd.grad(native, x, grad), stock_grad, atol=2e-6, rtol=tolerance)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_swiglu_keeps_projection_values_and_gradients(install_patches, dtype):
    torch.manual_seed(15)
    mlp = hf.MuseGlimmerTextMLP(MuseGlimmerTextConfig(**TINY_MUSE_GLIMMER_TEXT_CONFIG)).to(dtype)
    x = torch.randn(2, 3, mlp.hidden_size).to(dtype).requires_grad_()
    stock = muse_glimmer._MLP_FORWARD(mlp, x)
    install_patches()
    composed = mlp.down_proj(rounded_swiglu(mlp.gate_proj(x), mlp.up_proj(x)))
    inputs = (x, *mlp.parameters())
    grad = torch.randn_like(stock)
    expected_grads = torch.autograd.grad(stock, inputs, grad)
    for result in (mlp(x), composed):
        torch.testing.assert_close(result, stock, atol=0, rtol=0)
        torch.testing.assert_close(torch.autograd.grad(result, inputs, grad), expected_grads, atol=0, rtol=0)


def _run_lora(projection, x, checkpoint_mode):
    torch.manual_seed(31)
    x = x.detach().requires_grad_()
    result = projection(x) if checkpoint_mode is None else checkpoint(projection, x, use_reentrant=checkpoint_mode)
    result.sum().backward()
    grads = {name: param.grad for name, param in projection.named_parameters()}
    assert grads["base_layer.weight"] is None
    return result, x.grad, grads, torch.random.get_rng_state()


@pytest.mark.parametrize("checkpoint_mode", [None, False, True])
@pytest.mark.parametrize("mode", ["active", "disabled", "merged", "different_scale", "outside_text", "opted_in"])
def test_lora_epilogue_matches_peft_and_dropout(install_patches, monkeypatch, mode, checkpoint_mode):
    torch.manual_seed(24)
    stock_forward = install_patches()
    layer = hf.MuseGlimmerTextDecoderLayer(MuseGlimmerTextConfig(**TINY_MUSE_GLIMMER_TEXT_CONFIG), layer_idx=0)
    base = layer.mlp.up_proj
    if mode in ("outside_text", "opted_in"):
        base = torch.nn.Linear(base.in_features, base.out_features, bias=False)
    config = LoraConfig(lora_dropout=0.05, init_lora_weights=False)
    projection = LoraLinear(base.requires_grad_(False), "default", config, r=4, lora_alpha=8).bfloat16()
    assert projection.lora_B.default.weight.count_nonzero()
    if mode == "disabled":
        projection.enable_adapters(False)
    elif mode == "merged":
        projection.merge()
    elif mode == "different_scale":
        projection.set_scale("default", 1.5)
    elif mode == "opted_in":
        lora_addmm.install_fast_peft_lora(projection)
    reference = copy.deepcopy(projection)
    reference.forward = MethodType(stock_forward, reference)
    x = torch.randn(2, 11, base.in_features).bfloat16()
    expected = _run_lora(reference, x, checkpoint_mode)
    epilogue = lora_addmm.lora_addmm
    scales = []

    def record_scale(base, h, lora_b, scale):
        scales.append(scale)
        return epilogue(base, h, lora_b, scale)

    monkeypatch.setattr(lora_addmm, "lora_addmm", record_scale)
    actual = _run_lora(projection, x, checkpoint_mode)
    assert bool(scales) == (mode in ("active", "different_scale", "opted_in"))
    assert all(scale == projection.scaling["default"] for scale in scales)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_vision_features_and_gradients_are_bitwise_unchanged(install_patches):
    torch.manual_seed(44)
    config = MuseGlimmerConfig(
        text_config=TINY_MUSE_GLIMMER_TEXT_CONFIG,
        vision_config=TINY_MUSE_GLIMMER_VISION_CONFIG,
        **TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
    )
    model = hf.MuseGlimmerModel(config).eval()
    pixels = torch.rand(16, model.vision_tower.patch_embedder.patch_embedding.in_features)
    grid = torch.tensor([[1, 4, 4]])
    expected = model.get_image_features(pixels, grid).pooler_output[0]
    media = (
        *model.vision_tower.parameters(),
        *model.vision_adapter.parameters(),
        *model.vision_projection.parameters(),
    )
    expected_grads = torch.autograd.grad(expected.sum(), media)
    install_patches()
    actual = model.get_image_features(pixels, grid).pooler_output[0]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), media), expected_grads, atol=0, rtol=0)


def _saved_lora_decoder(dropout_p, dtype):
    torch.manual_seed(83)
    config = MuseGlimmerTextConfig(**TINY_MUSE_GLIMMER_TEXT_CONFIG)
    config._attn_implementation = "eager"
    layer = hf.MuseGlimmerTextDecoderLayer(config, layer_idx=0).requires_grad_(False)
    _install_decoder_adapters(layer, rank=4, dropout=dropout_p)
    layer.gradient_checkpointing = True
    layer._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)
    return layer.to(dtype)


def _train_saved_decoder(layer, save_output, monkeypatch, x, cos, sin, dys):
    monkeypatch.setenv("HALO_MUSE_GLIMMER_SAVE_LORA_OUTPUT", "1" if save_output else "0")
    qkv = muse_glimmer._pack_lora_projections(layer.self_attn, ("q_proj", "k_proj", "v_proj"))
    gate_up = muse_glimmer._pack_lora_projections(layer.mlp, ("gate_proj", "up_proj"))
    assert qkv is not None and gate_up is not None
    policy = build_frozen_mm_policy((qkv, gate_up))
    assert install_selective_recompute((layer,), lambda _tokens: policy) == 1
    params = [p for p in layer.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-2)
    adds = Counter()
    apply_slices = lora_addmm._apply_lora_b_slices

    def count_adds(base_out, *args, **kwargs):
        adds[base_out.size(-1)] += 1
        return apply_slices(base_out, *args, **kwargs)

    monkeypatch.setattr(lora_addmm, "_apply_lora_b_slices", count_adds)
    losses, grads = [], []
    for step, dy in enumerate(dys):
        torch.manual_seed(100 + step)
        with set_checkpoint_early_stop(False):
            out = layer(x, position_embeddings=(cos, sin))
            loss = (out.float() * dy.float()).sum()
            step_grads = torch.autograd.grad(loss, (x, *params))
        for param, grad in zip(params, step_grads[1:], strict=True):
            param.grad = grad
        optimizer.step()
        losses.append(loss.detach())
        grads.append(step_grads)
    monkeypatch.setattr(lora_addmm, "_apply_lora_b_slices", apply_slices)
    adapters = {name: p.detach().clone() for name, p in layer.named_parameters() if "lora_" in name}
    return losses, grads, adapters, adds, gate_up.size(0), qkv.size(0)


@pytest.mark.parametrize("dropout_p", [0.0, 0.05])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_saved_gate_up_keeps_the_lora_output_with_the_same_bits(install_patches, monkeypatch, dropout_p, dtype):
    install_patches()
    stock = _saved_lora_decoder(dropout_p, dtype)
    saved = copy.deepcopy(stock)
    x = torch.randn(2, 7, stock.hidden_size, dtype=dtype, requires_grad=True)
    cos, sin = torch.randn(2, 2, 7, stock.config.head_dim, dtype=dtype)
    dys = [torch.randn_like(x) / x.numel() for _ in range(3)]

    off = _train_saved_decoder(stock, False, monkeypatch, x, cos, sin, dys)
    on = _train_saved_decoder(saved, True, monkeypatch, x, cos, sin, dys)

    assert len(on[2]) == 14
    torch.testing.assert_close(on[:3], off[:3], atol=0, rtol=0)
    gate_up_width, qkv_width = on[4], on[5]
    # Each step runs one forward and one replay. Saving the finished gate/up projection drops its replayed add.
    assert off[3] == {gate_up_width: 2 * len(dys), qkv_width: 2 * len(dys)}
    assert on[3] == {gate_up_width: len(dys), qkv_width: 2 * len(dys)}


def test_frozen_policy_saves_the_packed_lora_projection_by_its_weight():
    weight, other = torch.randn(6, 4), torch.randn(6, 4)
    policy = build_frozen_mm_policy((weight,))
    op = torch.ops.halo.packed_lora_projection.default
    x, h, wb = torch.randn(3, 4), torch.randn(3, 2), torch.randn(6, 2)
    assert policy(None, op, x, weight, [h], [wb], [6], [0.5]) is CheckpointPolicy.MUST_SAVE
    assert policy(None, op, x, other, [h], [wb], [6], [0.5]) is CheckpointPolicy.PREFER_RECOMPUTE
    assert policy(None, torch.ops.aten.mm.default, x, weight.t()) is CheckpointPolicy.MUST_SAVE


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_packed_lora_projection_matches_the_gemm_and_slice_adds(dtype):
    torch.manual_seed(5)
    x, weight = torch.randn(5, 8, dtype=dtype), torch.randn(12, 8, dtype=dtype)
    h_cat = torch.randn(5, 6, dtype=dtype)
    h_slices = h_cat.split((4, 2), dim=-1)
    w_b = (torch.randn(7, 4, dtype=dtype), torch.randn(5, 2, dtype=dtype))
    expected = lora_addmm._apply_lora_b_slices(
        torch.mm(x, weight.t()), h_slices, w_b, (7, 5), (0.5, 2.0), inplace=False
    )
    actual = lora_addmm.packed_lora_projection(x, weight, list(h_slices), list(w_b), [7, 5], [0.5, 2.0])
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.library.opcheck(
        torch.ops.halo.packed_lora_projection.default, (x, weight, list(h_slices), list(w_b), [7, 5], [0.5, 2.0])
    )


def test_importing_muse_glimmer_registers_the_frozen_mm_saved_probe():
    # Kernels may not import models, so selective_recompute registers the probe when it is imported. The SFT path
    # gets it through muse_glimmer's module-level import. A fresh interpreter imports only the family module and reads
    # both modules from sys.modules, so the check itself never imports selective_recompute.
    probe = (
        "import sys\n"
        "import halo.models.families.muse_glimmer\n"
        "kernels = sys.modules.get('halo.kernels.lora_addmm')\n"
        "recompute = sys.modules.get('halo.models.selective_recompute')\n"
        "ok = None not in (kernels, recompute) and kernels._frozen_mm_saved_probe is recompute.is_frozen_mm_saved\n"
        "sys.exit(17 if ok else 3)\n"  # 17 only after the identity check ran, so an early exit 0 cannot pass
    )
    result = subprocess.run([sys.executable, "-c", probe], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert result.returncode == 17, (
        "importing halo.models.families.muse_glimmer did not register selective_recompute.is_frozen_mm_saved as the "
        f"lora_addmm frozen-GEMM probe (exit {result.returncode}).\n{result.stdout}\n{result.stderr}"
    )


def test_muse_glimmer_row_split_guards_and_position_restarts():
    ids = torch.zeros((2, 4), dtype=torch.long)
    # Row 0 restarts position_ids at token 2 (packed docs); row 1 is monotonic.
    pos = torch.tensor([[0, 1, 0, 1], [0, 1, 2, 3]], dtype=torch.long)
    meta = muse_glimmer_sft._collect_cpu_sideband({"input_ids": ids, "position_ids": pos})
    assert meta is not None
    assert meta["is_arange_pos"] is False
    assert meta["row_no_restart"] == (False, True)

    # Accelerator gradient_accumulation_steps > 1 must skip row split to avoid 1/ga scaling into unit_grad_out CE.
    trainer = SimpleNamespace(
        label_smoother=None,
        compute_loss_func=None,
        is_in_train=True,
        accelerator=SimpleNamespace(num_processes=1, scaler=None, gradient_accumulation_steps=2),
        is_deepspeed_enabled=False,
        aux_loss_enabled=False,
        current_gradient_accumulation_steps=2,
    )
    reason = muse_glimmer_sft._muse_row_split_skip_reason(
        trainer, {"input_ids": ids}, torch.zeros_like(ids), num_items_in_batch=8, return_outputs=False, tree_plan=None
    )
    assert reason is not None and "gradient accumulation" in reason


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
