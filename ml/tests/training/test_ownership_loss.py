"""The vectorized ownership loss against the loop over cards that it replaced."""

from __future__ import annotations

import pytest
import torch
from literature_ai.contracts.errors import ContractError
from literature_ai.reasoning.constraints import IMPOSSIBLE, POSSIBLE
from literature_ai.training.ownership import (
    check_ownership_labels,
    expected_calibration_error,
    masked_ownership_loss,
    ownership_loss,
)
from tests.training.ownership_reference import reference_ownership_loss

DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    ),
]


def random_batch(seed: int, device: str, size: int = 6, scale: float = 3.0):
    """Resolved cards, known owners, ruled-out seats and one example without unknown cards."""
    generator = torch.Generator().manual_seed(seed)

    def chance(share: float, *shape: int) -> torch.Tensor:
        return torch.rand(shape, generator=generator) < share

    logits = torch.randn(size, 54, 6, generator=generator) * scale
    owners = torch.randint(0, 6, (size, 54), generator=generator)
    owners[chance(0.2, size, 54)] = -1
    unresolved = (owners >= 0) & chance(0.9, size, 54)
    unknown = chance(0.7, size, 54)
    unknown[0] = False
    constraints = torch.where(chance(0.3, size, 54, 6), IMPOSSIBLE, POSSIBLE).to(torch.int8)
    constraints.scatter_(-1, owners.clamp(min=0).unsqueeze(-1), POSSIBLE)
    eligible = (constraints != IMPOSSIBLE) & chance(0.9, size, 54, 6)
    batch = (logits, owners, unresolved, unknown, constraints, eligible)
    return tuple(value.to(device) for value in batch)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("scale", [0.1, 3.0, 40.0])
def test_loss_gradients_and_metrics_match_the_loop(device, seed, scale) -> None:
    logits, *labels, eligible = random_batch(seed, device, scale=scale)
    old_logits = logits.clone().requires_grad_()
    new_logits = logits.clone().requires_grad_()
    old, expected = reference_ownership_loss(old_logits, *labels, eligible)
    new, checks = ownership_loss(new_logits, *labels)
    old.backward()
    new.backward()
    torch.testing.assert_close(new, old, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(new_logits.grad, old_logits.grad, rtol=1e-5, atol=1e-8)
    assert checks.tolist()[1:] == [expected["unknown_count"], 0]
    assert checks[0].item() == pytest.approx(expected["nll_sum"], rel=1e-6)

    _loss, measured = masked_ownership_loss(logits, *labels, eligible)
    calibration = expected_calibration_error(expected.pop("confidences"), expected.pop("corrects"))
    assert measured["ece"] == pytest.approx(calibration, abs=1e-6)
    rows = torch.tensor(expected.pop("per_example"), dtype=torch.float64)
    torch.testing.assert_close(torch.tensor(measured["per_example"]), rows, rtol=1e-6, atol=1e-6)
    for name, value in expected.items():
        assert measured[name] == pytest.approx(value, rel=1e-5, abs=1e-6), name


@pytest.mark.parametrize("device", DEVICES)
def test_cards_that_are_not_scored_cannot_reach_the_gradient(device) -> None:
    logits, *labels, _eligible = random_batch(1, device)
    owners, unresolved, unknown, _constraints = labels
    unscored = ~(unresolved & unknown & (owners >= 0))
    logits[unscored] = float("nan")
    logits.requires_grad_()
    loss, _checks = ownership_loss(logits, *labels)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()
    assert not logits.grad[unscored].any()


@pytest.mark.parametrize("device", DEVICES)
def test_wrong_labels_are_still_refused(device) -> None:
    logits, owners, unresolved, unknown, constraints, _eligible = random_batch(2, device)
    nothing = torch.zeros_like(unknown)
    row, card = (unresolved & ~unknown).nonzero()[0].tolist()
    # Also a known card, which the loss itself does not use.
    constraints[row, card, owners[row, card]] = IMPOSSIBLE
    for mask, message in ((unknown, "excluded the true owner"), (nothing, "excluded")):
        labels = (owners, unresolved, mask, constraints)
        with pytest.raises(ContractError, match=message):
            masked_ownership_loss(logits, *labels)
        _loss, checks = ownership_loss(logits, *labels)
        with pytest.raises(ContractError, match=message):
            check_ownership_labels(*checks.tolist()[1:])
    constraints.fill_(POSSIBLE)
    with pytest.raises(ContractError, match="no unknown unresolved labels"):
        masked_ownership_loss(logits, owners, unresolved, nothing, constraints)
