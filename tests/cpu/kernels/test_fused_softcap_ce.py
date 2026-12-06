"""CPU parity and edge-case tests for ``halo.kernels.fused_softcap_ce`` (frozen BF16 head)."""

import pytest
import torch
import torch.nn.functional as F
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.kernels.fused_softcap_ce import fused_chunked_softcap_cross_entropy

SCALE, CAP = 0.19611613513818404, 20.0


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
    logits = torch.tanh(F.linear(hidden, weight) * SCALE / CAP) * CAP
    expected = ForCausalLMLoss(logits, labels, 6, num_items_in_batch=1 if ignored else None)
    actual, predictions, entropy = fused_chunked_softcap_cross_entropy(
        hidden, weight, shifted, softcap=CAP, logit_scale=SCALE, chunk_size=2
    )
    logps = logits.float().log_softmax(dim=-1)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(entropy, -(logps.exp() * logps).sum(dim=-1)[valid].sum(), rtol=1e-6, atol=1e-7)
    assert torch.equal(predictions, torch.where(valid, logits.argmax(dim=-1), -1))
    assert logits[0, 0, 0] == logits[0, 0, 1] == CAP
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
    hidden = torch.tensor([[1.0, 0.0], [0.0, 1.0]], device=device, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.tensor([[0.0, 0.25], [0.0, 0.5], [0.0, 0.75], [0.0, 1.0]], device=device, dtype=torch.bfloat16)
    labels = torch.tensor([0, -100], device=device)
    count = torch.tensor(13)
    logits = (F.linear(hidden, weight) * SCALE / CAP).tanh() * CAP
    expected = ForCausalLMLoss(logits, None, 4, num_items_in_batch=count, shift_labels=labels)
    actual, _, _ = fused_chunked_softcap_cross_entropy(
        hidden, weight, labels, softcap=CAP, logit_scale=SCALE, reduction="sum", num_items_in_batch=count
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual, hidden), torch.autograd.grad(expected, hidden), rtol=0, atol=0
    )


def test_all_ignored_and_extreme_logits_stay_finite():
    torch.manual_seed(1)
    weight = torch.randn(64, 16).bfloat16()
    hidden = torch.randn(8, 16).bfloat16().requires_grad_()
    targets = torch.full((8,), -100, dtype=torch.int64)
    loss, predicted, entropy = fused_chunked_softcap_cross_entropy(
        hidden, weight, targets, softcap=30.0, logit_scale=1.0, chunk_size=4
    )
    loss.backward()
    assert loss.item() == 0.0 and entropy.item() == 0.0
    assert (predicted == -1).all()
    assert torch.isfinite(hidden.grad).all() and (hidden.grad == 0).all()

    big = (torch.randn(8, 16) * 500.0).bfloat16().requires_grad_()
    loss, _, entropy = fused_chunked_softcap_cross_entropy(
        big, weight * 10, torch.randint(0, 64, (8,)), softcap=30.0, logit_scale=1.0, chunk_size=4
    )
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(entropy) and torch.isfinite(big.grad).all()


@pytest.mark.parametrize(
    ("change", "error"),
    (
        ({"weight": torch.zeros(4, 2, dtype=torch.bfloat16, requires_grad=True)}, ValueError),
        ({"hidden": torch.zeros(2, 2)}, ValueError),
        ({"reduction": "none"}, ValueError),
        ({"softcap": 0.0}, ValueError),
        ({"logit_scale": float("nan")}, ValueError),
        ({"num_items_in_batch": 3}, ValueError),
    ),
)
def test_refuses_inputs_outside_the_frozen_bf16_head(change, error):
    kwargs = {
        "hidden": torch.zeros(2, 2, dtype=torch.bfloat16),
        "weight": torch.zeros(4, 2, dtype=torch.bfloat16),
        "targets": torch.tensor([0, 1]),
        "softcap": CAP,
        "logit_scale": SCALE,
    } | change
    with pytest.raises(error):
        fused_chunked_softcap_cross_entropy(**kwargs)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
