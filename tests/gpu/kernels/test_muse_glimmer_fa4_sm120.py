#!/usr/bin/env python
"""Muse Glimmer's SM120 FA4 geometry and release-width BF16 head against independent torch references."""

import argparse
import json
from itertools import accumulate, pairwise

import torch
import torch.nn.functional as F
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.kernels.fused_softcap_ce import fused_chunked_softcap_cross_entropy
from tests.common.harness import gpu_test_main
from tests.common.numerics import max_abs_rel_err
from tests.common.rank_log import log
from tests.common.repo import REPO_ROOT

TEXT = json.loads((REPO_ROOT / "tests" / "common" / "muse_glimmer_release_config.json").read_text())["text_config"]
HEADS, KV_HEADS, DIM = (TEXT[key] for key in ("num_attention_heads", "num_key_value_heads", "head_dim"))
WINDOW = TEXT["sliding_window"]
# Peak-relative error allows BF16 rounding in FA4's softmax and its two reduced gradients.
ATTENTION_TOL = {"out": 0.008, "dq": 0.015, "dk": 0.015, "dv": 0.015}

parser = argparse.ArgumentParser()
parser.add_argument("--case", choices=("attention", "head"), required=True)
ARGS = parser.parse_args()


def _oracle(q, k, v, grad, lengths, left):
    parts = []
    for start, stop in pairwise(accumulate(lengths, initial=0)):
        q_doc, k_doc, v_doc = (t[start:stop].double().requires_grad_() for t in (q, k, v))
        key, value = (t.repeat_interleave(HEADS // KV_HEADS, dim=1) for t in (k_doc, v_doc))
        distance = torch.arange(stop - start, device=q.device)
        distance = distance[:, None] - distance[None, :]
        allowed = (distance >= 0) if left is None else ((distance >= 0) & (distance <= left))
        scores = torch.einsum("qhd,khd->hqk", q_doc, key) / DIM**0.5
        probs = scores.masked_fill(~allowed, float("-inf")).softmax(dim=-1)
        out = torch.einsum("hqk,khd->qhd", probs, value)
        grads = torch.autograd.grad(out, (q_doc, k_doc, v_doc), grad[start:stop].double())
        parts.append((out.detach(), *grads))
    return tuple(torch.cat(tensors, dim=0) for tensors in zip(*parts, strict=True))


def _attention_case(dense, varlen, lengths, layout, left):
    total = sum(lengths)
    options = {"device": "cuda", "dtype": torch.bfloat16}
    q = torch.randn(total, HEADS, DIM, **options) * TEXT["qk_scale_factor"]
    k, v = (torch.randn(total, KV_HEADS, DIM, **options) for _ in range(2))
    start = sum(lengths[: lengths.index(max(lengths))])
    # Force a visible contribution from the key that first drops out at window + 1.
    q[start + max(lengths) - 1, :, 0] = 24
    k[start, :, 0] = 24
    v[start, :, 0] = 8
    grad = torch.randn_like(q)
    ref = _oracle(q, k, v, grad, lengths, left)
    q, k, v = (t.requires_grad_() for t in (q, k, v))
    kwargs = {"causal": True}
    if left is not None:
        kwargs["window_size"] = (left, left)
    if layout == "dense":
        result = dense(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), **kwargs)
    else:
        cu = torch.tensor(list(accumulate(lengths, initial=0)), device="cuda", dtype=torch.int32)
        result = varlen(
            q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=max(lengths), max_seqlen_k=max(lengths), **kwargs
        )
    out = result[0] if isinstance(result, tuple) else result
    out = out.reshape_as(q)
    actual = out, *torch.autograd.grad(out, (q, k, v), grad)
    return {key: max_abs_rel_err(got, want) for key, got, want in zip(ATTENTION_TOL, actual, ref, strict=True)}


# Known SM120 flash-attn-4 (4.0.0b37) ragged varlen backward error on Muse Glimmer's 32:2 GQA geometry:
# measured dk/dv peak-rel err 1.06-1.17 vs ATTENTION_TOL 0.015 across 2047/2048/2049 full+sliding
# (out and dq pass). Direct FA4 (_fa4_whole_rows in muse_glimmer.py) calls dense flash_attn_func only,
# and the measured unpacked 1-row SFT path never invokes flash_attn_varlen_func; stock Halo/transformers
# still routes ragged rows (packing, padding_free, or padded batch > 1; collator_rules.py) to that
# varlen kernel under flash_attention_4, so those runs need another backend until upstream FA4 fixes it.
_RAGGED_VARLEN_XFAIL_KEYS = frozenset({"dk", "dv"})


def _attention_checks():
    from halo.kernels.jit_cache import ensure_fa4_kernel_cache_env  # noqa: PLC0415 - GPU cache env before FA4 import

    ensure_fa4_kernel_cache_env()
    from flash_attn.cute import flash_attn_func, flash_attn_varlen_func  # noqa: PLC0415 - optional GPU dependency

    checks = {"release_geometry": (HEADS, KV_HEADS, DIM, WINDOW) == (32, 2, 128, 2048)}
    metrics = {}
    for seq in (WINDOW - 1, WINDOW, WINDOW + 1):
        for layout in ("dense", "one_document", "ragged"):
            lengths = (73, seq, 149) if layout == "ragged" else (seq,)
            for name, left in (("full", None), ("sliding", WINDOW - 1)):
                torch.manual_seed(0)
                errors = _attention_case(flash_attn_func, flash_attn_varlen_func, lengths, layout, left)
                for key, error in errors.items():
                    label = f"{layout}_{name}_{seq}_{key}"
                    metrics[label] = error
                    if layout == "ragged" and key in _RAGGED_VARLEN_XFAIL_KEYS:
                        if error > ATTENTION_TOL[key]:
                            log(
                                f"XFAIL: {label} err={error:.4f} > tol={ATTENTION_TOL[key]} "
                                "(known SM120 FA4 ragged varlen dk/dv err 1.06-1.17; "
                                "untested by dense-only direct FA4; stock varlen hits this under packing/batch>1)"
                            )
                        continue
                    checks[label] = error <= ATTENTION_TOL[key]
    return checks, metrics


def _head_checks():
    torch.manual_seed(0)
    vocab, width = TEXT["vocab_size"], TEXT["hidden_size"]
    options = {"device": "cuda", "dtype": torch.bfloat16}
    weight = torch.empty(vocab, width, **options).normal_(std=width**-0.5)
    hidden = torch.randn(2, 5, width, **options)
    weight[:, 0] = 0
    weight[2, 0] = weight[-1, 0] = 1
    hidden[0, 0].zero_()
    hidden[0, 0, 0] = 4096
    hidden.requires_grad_()
    labels = torch.tensor([[17, 2, -100, 9, vocab - 1], [8, -100, 16, 7, -100]], device="cuda")
    shifted = F.pad(labels[:, 1:], (0, 1), value=-100)
    valid = shifted != -100
    scale, cap = TEXT["output_multiplier"], TEXT["final_logit_softcapping"]
    logits = torch.tanh(F.linear(hidden, weight) * scale / cap) * cap
    reference = ForCausalLMLoss(logits, labels, vocab)
    loss, pred, entropy = fused_chunked_softcap_cross_entropy(
        hidden, weight, shifted, softcap=cap, logit_scale=scale, chunk_size=2
    )
    logps = logits.detach().float().log_softmax(-1)
    expected_entropy = -(logps.exp() * logps).sum(-1)[valid].sum()
    expected_pred = torch.where(valid, logits.detach().argmax(-1), -1)
    (want,) = torch.autograd.grad(reference * -7.375, hidden)
    (got,) = torch.autograd.grad(loss * -7.375, hidden)
    error = max_abs_rel_err(got, want)
    return {
        "release_head": (vocab, width) == (202048, 6656),
        "loss": bool(torch.isclose(loss, reference, atol=1e-6, rtol=2e-6)),
        "first_tied_index": logits[0, 0, 2].item() == logits[0, 0, -1].item() == cap and pred[0, 0].item() == 2,
        "predictions": torch.equal(pred, expected_pred),
        "entropy": bool(torch.isclose(entropy, expected_entropy, atol=1e-6, rtol=2e-6)),
        "scaled_hidden_grad": error <= 0.008,
        "ignored_hidden_grad": not bool(got[~valid].any()),
        "frozen_head": weight.grad is None,
    }, {"hidden_grad_error": error, "loss_error": abs(loss.item() - reference.item())}


@gpu_test_main(exact_world_size=1, partial_state=False, prefix="muse_glimmer_fa4_sm120")
def run(_ctx):
    checks, metrics = _attention_checks() if ARGS.case == "attention" else _head_checks()
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    if ARGS.case == "attention" and (not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0)):
        log("SKIP: Glimmer FA4 qualification requires SM120")
        raise SystemExit(0)
    run()
