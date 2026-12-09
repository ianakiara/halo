"""CPU parity and edge-case tests for ``halo.kernels.fused_softcap_ce``."""

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from transformers.loss.loss_utils import ForCausalLMLoss

import halo.kernels.fused_softcap_ce as ce
from halo.kernels.fused_softcap_ce import (
    eager_softcap_cross_entropy,
    fused_chunked_softcap_cross_entropy,
)


@pytest.mark.parametrize("upstream", [1.0, -7.375, 0.003137])
@pytest.mark.parametrize("ignored", [False, True], ids=["mixed", "all_ignored"])
def test_scaled_frozen_head_replays_stock_bf16_backward(upstream, ignored):
    weight = torch.eye(6, dtype=torch.bfloat16)
    weight[1] = weight[0]
    hidden = torch.tensor(
        [
            [[4096, 0, 0, 0, 0, 0], [0.375, -3, 0, 1, 0, 0], [2, 0, 1, -3, 4, 0], [6, 0, 0, 0, 0, 0]],
            [[-4096, 0, 0, 0, 0, 0], [0.25, 0, -2, 3, 0, 0], [-3, 0, 1, -2, 4, -2], [2, 0, 0, 0, 0, 0]],
        ],
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    labels = torch.tensor([[5, 0, -100, 4], [4, -100, 3, 1]])
    if ignored:
        labels[:, 1:] = -100
    shifted = F.pad(labels[:, 1:], (0, 1), value=-100)
    valid = shifted != -100
    scale, cap = 0.19611613513818404, 20.0
    logits = torch.tanh(F.linear(hidden, weight) * scale / cap) * cap
    expected = ForCausalLMLoss(logits, labels, 6, num_items_in_batch=1 if ignored else None)
    actual, predictions, entropy = fused_chunked_softcap_cross_entropy(
        hidden, weight, shifted, softcap=cap, logit_scale=scale, chunk_size=2, return_entropy=True
    )
    logps = logits.float().log_softmax(dim=-1)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(entropy, -(logps.exp() * logps).sum(dim=-1)[valid].sum(), rtol=1e-6, atol=1e-7)
    assert torch.equal(predictions, torch.where(valid, logits.argmax(dim=-1), -1))
    assert logits[0, 0, 0] == logits[0, 0, 1] == cap
    assert predictions[0, 0] == (-1 if ignored else 0)
    assert (predictions[:, -1] == -1).all()
    (want,) = torch.autograd.grad(expected * upstream, hidden)
    (got,) = torch.autograd.grad(actual * upstream, hidden)
    assert torch.equal(got, want)
    assert not got[~valid].any()
    assert weight.grad is None


@pytest.mark.parametrize(
    "device",
    ("cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))),
)
def test_step_divisor_precedes_bf16_head_gradient_rounding(device):
    options = {"device": device, "dtype": torch.bfloat16, "requires_grad": True}
    hidden = torch.tensor([[1.0, 0.0], [0.0, 1.0]], **options)
    weight = torch.tensor([[0.0, 0.25], [0.0, 0.5], [0.0, 0.75], [0.0, 1.0]], **options)
    bias = torch.zeros(4, **options)
    labels = torch.tensor([0, -100], device=device)
    count = torch.tensor(13)
    logits = (torch.nn.functional.linear(hidden, weight, bias) / 30.0).tanh() * 30.0
    expected = ForCausalLMLoss(logits, None, 4, num_items_in_batch=count, shift_labels=labels)
    actual = fused_chunked_softcap_cross_entropy(
        hidden, weight, labels, bias=bias, reduction="sum", num_items_in_batch=count
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for got, want in zip(
        torch.autograd.grad(actual, (hidden, weight, bias)),
        torch.autograd.grad(expected, (hidden, weight, bias)),
        strict=True,
    ):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("softcap", [30.0, None])
def test_fused_matches_eager_and_returns_argmax(reduction, with_bias, softcap):
    torch.manual_seed(0)
    n, h, v_full, vocab = 24, 32, 80, 73
    hidden = torch.randn(n, h, requires_grad=True)
    weight = torch.randn(v_full, h, requires_grad=True)
    bias = torch.randn(v_full, requires_grad=True) if with_bias else None
    targets = torch.randint(0, vocab, (n,))
    targets[0] = -100
    targets[5] = -100

    # Poison an ignored row with NaN to prove zero-row masking prevents gradient corruption.
    h_fused = hidden.detach().clone()
    h_fused[0] = float("nan")
    h_fused.requires_grad_(True)
    w_fused = weight.detach().clone().requires_grad_(True)
    b_fused = None if bias is None else bias.detach().clone().requires_grad_(True)

    loss_fused, pred = fused_chunked_softcap_cross_entropy(
        h_fused,
        w_fused,
        targets,
        bias=b_fused,
        softcap=softcap,
        ignore_index=-100,
        vocab_size=vocab,
        chunk_size=7,
        vocab_tile=19,
        reduction=reduction,
        return_predicted_tokens=True,
    )
    gw = torch.linspace(0.5, 1.5, n)
    loss_fused.backward(gw if reduction == "none" else None)

    loss_ref = eager_softcap_cross_entropy(
        hidden, weight, targets, bias=bias, softcap=softcap, ignore_index=-100, vocab_size=vocab, reduction=reduction
    )
    loss_ref.backward(gw if reduction == "none" else None)

    torch.testing.assert_close(loss_fused, loss_ref, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(h_fused.grad, hidden.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(w_fused.grad, weight.grad, rtol=1e-4, atol=1e-5)
    assert (w_fused.grad[vocab:] == 0).all()
    if with_bias:
        torch.testing.assert_close(b_fused.grad, bias.grad, rtol=1e-4, atol=1e-5)
        assert (b_fused.grad[vocab:] == 0).all()

    with torch.no_grad():
        logits = torch.nn.functional.linear(hidden, weight[:vocab], None if bias is None else bias[:vocab])
        if softcap:
            logits = torch.tanh(logits / softcap) * softcap
        want_pred = torch.where(targets != -100, logits.argmax(dim=-1), torch.full_like(targets, -1))
    assert torch.equal(pred, want_pred)


def test_all_ignored_and_extreme_logits_stay_finite():
    torch.manual_seed(1)
    h = torch.randn(8, 16, requires_grad=True)
    w = torch.randn(64, 16, requires_grad=True)
    targets = torch.full((8,), -100, dtype=torch.int64)
    loss = fused_chunked_softcap_cross_entropy(h, w, targets, softcap=30.0, chunk_size=4, vocab_tile=16)
    loss.backward()
    assert loss.item() == 0.0
    assert torch.isfinite(h.grad).all() and (h.grad == 0).all()
    assert torch.isfinite(w.grad).all() and (w.grad == 0).all()

    h2 = (torch.randn(8, 16) * 500.0).requires_grad_(True)
    w2 = (torch.randn(64, 16) * 10.0).requires_grad_(True)
    t2 = torch.randint(0, 64, (8,))
    loss2 = fused_chunked_softcap_cross_entropy(h2, w2, t2, softcap=30.0, chunk_size=4, vocab_tile=16)
    loss2.backward()
    assert torch.isfinite(loss2).all() and torch.isfinite(h2.grad).all() and torch.isfinite(w2.grad).all()


def test_uncapped_large_logits_empty_batch_and_leading_neg_inf():
    # 1) Shifted large uncapped logits [1e8, 1e8]: must keep ln(2) and [-0.5, 0.5] exact (no m + log_s rounding).
    h = torch.tensor([[1.0]], dtype=torch.float32, requires_grad=True)
    w = torch.tensor([[1e8], [1e8]], dtype=torch.float32, requires_grad=True)
    t = torch.tensor([0], dtype=torch.int64)
    loss = fused_chunked_softcap_cross_entropy(h, w, t, softcap=None, reduction="mean")
    loss.backward()
    torch.testing.assert_close(loss, torch.tensor(2.0).log(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(w.grad, torch.tensor([[-0.5], [0.5]]), rtol=1e-5, atol=1e-5)

    # 2) Leading -inf logits (via bias) must NOT trigger -inf - -inf -> NaN.
    h_inf = torch.zeros((1, 1), dtype=torch.float32, requires_grad=True)
    w_inf = torch.zeros((1025, 1), dtype=torch.float32, requires_grad=True)
    b_inf = torch.full((1025,), float("-inf"), dtype=torch.float32)
    b_inf[-1] = 0.0
    t_inf = torch.tensor([1024], dtype=torch.int64)
    loss_inf = fused_chunked_softcap_cross_entropy(h_inf, w_inf, t_inf, bias=b_inf, softcap=None, reduction="mean")
    loss_inf.backward()
    assert torch.isfinite(loss_inf).all() and abs(loss_inf.item()) < 1e-6
    assert torch.isfinite(h_inf.grad).all() and torch.isfinite(w_inf.grad).all()

    # 3) Empty [0, H] batch with trainable weight & reduction="none" or "sum" preserves shape and autograd graph.
    for red in ("mean", "sum", "none"):
        h0 = torch.empty((0, 8), dtype=torch.float32)
        w0 = torch.randn((16, 8), dtype=torch.float32, requires_grad=True)
        t0 = torch.empty((0,), dtype=torch.int64)
        l0 = fused_chunked_softcap_cross_entropy(h0, w0, t0, softcap=30.0, reduction=red)
        assert l0.shape == ((0,) if red == "none" else ())
        l0.sum().backward()
        assert w0.grad is not None and (w0.grad == 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype,tol", [(torch.bfloat16, 1e-2), (torch.float16, 2e-3), (torch.float32, 1e-4)])
@pytest.mark.parametrize("reduction,divisor", [("mean", 1.0), ("sum", 7.0)])
@pytest.mark.parametrize("fp32_softcap", [False, True])
def test_cuda_single_pass_matches_eager_and_prevents_fp16_overflow(dtype, tol, reduction, divisor, fp32_softcap):
    torch.manual_seed(11)
    n, h, v_full, vocab = 96, 32, 160, 141
    hidden = (torch.randn(n, h, device="cuda") * 0.5).to(dtype).requires_grad_(True)
    weight = (torch.randn(v_full, h, device="cuda") * 0.5).to(dtype).requires_grad_(True)
    bias = (torch.randn(v_full, device="cuda") * 0.1).to(dtype).requires_grad_(True)
    targets = torch.randint(0, vocab, (n,), device="cuda")
    targets[0] = -100
    targets[33] = -100

    h_f = hidden.detach().clone()
    h_f[0] = float("nan")
    h_f.requires_grad_(True)
    w_f = weight.detach().clone().requires_grad_(True)
    b_f = bias.detach().clone().requires_grad_(True)

    loss_f, pred = fused_chunked_softcap_cross_entropy(
        h_f,
        w_f,
        targets,
        bias=b_f,
        softcap=30.0,
        vocab_size=vocab,
        chunk_size=32,
        reduction=reduction,
        return_predicted_tokens=True,
        fp32_softcap=fp32_softcap,
    )
    (loss_f / divisor).backward()

    loss_ref = eager_softcap_cross_entropy(
        hidden,
        weight,
        targets,
        bias=bias,
        softcap=30.0,
        vocab_size=vocab,
        reduction=reduction,
        fp32_softcap=fp32_softcap,
    )
    (loss_ref / divisor).backward()

    torch.testing.assert_close(loss_f, loss_ref, rtol=tol, atol=tol)
    torch.testing.assert_close(h_f.grad, hidden.grad, rtol=tol, atol=tol)
    torch.testing.assert_close(w_f.grad, weight.grad, rtol=tol, atol=tol)
    torch.testing.assert_close(b_f.grad, bias.grad, rtol=tol, atol=tol)
    assert (w_f.grad[vocab:] == 0).all() and (b_f.grad[vocab:] == 0).all()
    assert pred[0].item() == -1 and pred[33].item() == -1

    if dtype == torch.float16 and reduction == "sum":
        h_big = torch.full((8, 1), 12_000.0, device="cuda", dtype=torch.float16, requires_grad=True)
        w_big = torch.zeros(4, 1, device="cuda", dtype=torch.float16, requires_grad=True)
        t_big = torch.zeros(8, device="cuda", dtype=torch.long)
        l_big = fused_chunked_softcap_cross_entropy(h_big, w_big, t_big, reduction="sum", chunk_size=4)
        _, gw = torch.autograd.grad(l_big / 8, (h_big, w_big))
        torch.testing.assert_close(
            gw[:, 0], torch.tensor([-9000, 3000, 3000, 3000], device="cuda", dtype=torch.float16)
        )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_inkling2_aligned_frozen_vocab_preserves_loss_prediction_and_hidden_grad(device, dtype):
    if device == "cuda" and not (torch.cuda.is_available() and ce._HAS_TRITON):
        pytest.skip("requires CUDA and Triton")
    vocab, width = 200_058, 64
    generator = torch.Generator(device=device).manual_seed(11)
    inputs = torch.rand((5, width), device=device, generator=generator).to(dtype)
    weight = -torch.rand((vocab, width), device=device, generator=generator).to(dtype) * 0.125
    padded = torch.cat((weight, weight.new_full((6, width), 2.0)))
    target = torch.tensor([vocab - 1, -100, 17, 120_001, 1], device=device)

    def run(rows, align):
        hidden = inputs.clone().requires_grad_()
        with patch.object(ce, "_project", wraps=ce._project) as project:
            loss, predicted = fused_chunked_softcap_cross_entropy(
                hidden,
                rows,
                target,
                vocab_size=vocab,
                return_predicted_tokens=True,
                fp32_softcap=True,
                align_frozen_vocab=align,
            )
            loss.backward()
        if device == "cuda":
            assert project.call_args_list
            expected_width = vocab + 6 if align else vocab
            for call in project.call_args_list:
                operand = call.args[2]
                assert operand.size(0) == expected_width
                if rows is padded:
                    assert operand.data_ptr() == padded.data_ptr()
        return loss.detach(), predicted, hidden.grad

    loss, tokens, grad = run(weight, False)
    for rows in (weight, padded):
        aligned_loss, aligned_tokens, aligned_grad = run(rows, True)
        tol = 0 if device == "cpu" else (2e-4 if dtype == torch.bfloat16 else 9e-5)
        torch.testing.assert_close(aligned_loss, loss, rtol=0, atol=tol)
        assert torch.equal(aligned_tokens, tokens)
        torch.testing.assert_close(aligned_grad, grad, rtol=0, atol=tol)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
