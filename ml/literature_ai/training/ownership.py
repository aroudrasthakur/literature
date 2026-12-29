"""The ownership loss and its measurements, computed for a whole batch at once.

Training reads one small tensor back from the device per step. Evaluation reads
one per batch and keeps running sums, so neither holds a value per card.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from literature_ai.contracts.errors import ContractError
from literature_ai.reasoning.constraints import IMPOSSIBLE

CALIBRATION_BINS = 10
_MASKED = -1e9


def calibration_error(bins: np.ndarray) -> float:
    """Calibration error from the count, summed confidence and hits of each bin."""
    counts, confidence, hits = bins
    used = counts > 0
    if not used.any():
        return 0.0
    gaps = np.abs(hits[used] / counts[used] - confidence[used] / counts[used])
    return float((counts[used] / counts.sum() * gaps).sum())


def _calibration_bins(
    confidences: torch.Tensor, corrects: torch.Tensor, cards: torch.Tensor
) -> torch.Tensor:
    """Equal-width bins that include their upper edge. The first also includes 0."""
    values = confidences.reshape(-1).to(torch.float64)
    edges = torch.arange(CALIBRATION_BINS + 1, device=values.device, dtype=torch.float64)
    place = torch.bucketize(values, edges / CALIBRATION_BINS) - 1
    # A rounded probability can land just above 1.
    place = place.clamp(0, CALIBRATION_BINS - 1)
    bins = torch.arange(CALIBRATION_BINS, device=values.device).unsqueeze(1)
    member = (place.unsqueeze(0) == bins) & cards.reshape(-1)
    return torch.stack(
        [member.sum(1), (member * values).sum(1), (member * corrects.reshape(-1)).sum(1)]
    )


def expected_calibration_error(confidences: list[float], corrects: list[float]) -> float:
    """Top-label calibration error over equal-width bins, weighted by cards."""
    if not confidences:
        return 0.0
    values = torch.tensor(confidences, dtype=torch.float64)
    hits = torch.tensor(corrects, dtype=torch.float64)
    return calibration_error(
        _calibration_bins(values, hits, torch.ones_like(values).bool()).numpy()
    )


def ownership_loss(
    logits: torch.Tensor,
    true_owners: torch.Tensor,
    unresolved_mask: torch.Tensor,
    unknown_owner_mask: torch.Tensor,
    constraints: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean negative log-likelihood per unknown, unresolved card of the batch.

    Also returns the summed loss, the number of scored cards and the number of
    labels that a constraint rules out. They stay on the device, and the caller
    must pass them to `check_ownership_labels` before it uses the loss.
    """
    impossible = constraints == IMPOSSIBLE
    labelled = unresolved_mask & (true_owners >= 0)
    owners = true_owners.clamp(min=0).unsqueeze(-1)
    excluded = (labelled & impossible.gather(-1, owners).squeeze(-1)).sum()
    scored = labelled & unknown_owner_mask
    # Cards that are not scored are masked out entirely, so that nothing in them,
    # not even a nonfinite value, reaches the loss or its gradient.
    masked = logits.masked_fill(impossible | ~scored.unsqueeze(-1), _MASKED)
    nll = -torch.log_softmax(masked, dim=-1).gather(-1, owners).squeeze(-1)
    nll = nll.masked_fill(~scored, 0.0)
    count = scored.sum()
    checks = torch.stack([nll.detach().to(torch.float64).sum(), count, excluded])
    return nll.sum() / count.clamp(min=1), checks


def check_ownership_labels(scored: float, excluded: float) -> None:
    if excluded:
        raise ContractError("sound constraint excluded the true owner; data or reasoning error")
    if not scored:
        raise ContractError("supervised batch has no unknown unresolved labels")


@torch.no_grad()
def ownership_statistics(
    logits: torch.Tensor,
    true_owners: torch.Tensor,
    unresolved_mask: torch.Tensor,
    unknown_owner_mask: torch.Tensor,
    constraints: torch.Tensor,
    eligible: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Measure the predictions of a batch with a single read from the device.

    `constraints` mask the prediction. `eligible` only measures it, and defaults
    to the seats that the constraints allow.
    """
    impossible = constraints == IMPOSSIBLE
    labelled = unresolved_mask & (true_owners >= 0)
    scored = labelled & unknown_owner_mask
    owners = true_owners.clamp(min=0).unsqueeze(-1)
    excluded = (labelled & impossible.gather(-1, owners).squeeze(-1)).sum()

    masked = logits.masked_fill(impossible | ~labelled.unsqueeze(-1), _MASKED)
    log_probabilities = torch.log_softmax(masked, dim=-1)
    probabilities = log_probabilities.exp()
    predicted = masked.argmax(dim=-1, keepdim=True)
    correct = (predicted == owners).squeeze(-1)
    nll = -log_probabilities.gather(-1, owners).squeeze(-1)
    target = torch.zeros_like(probabilities).scatter(-1, owners, 1.0)
    brier = ((probabilities - target) ** 2).sum(-1)
    confidence = probabilities.gather(-1, predicted).squeeze(-1)

    # No mask is applied here, because a masked prediction could never violate anything.
    allowed = ~impossible if eligible is None else eligible
    raw = torch.softmax(logits.masked_fill(~scored.unsqueeze(-1), 0.0), dim=-1)
    violated = ~allowed.gather(-1, raw.argmax(dim=-1, keepdim=True)).squeeze(-1)
    ineligible = (raw * ~allowed).sum(-1)

    def total(values: torch.Tensor, cards: torch.Tensor) -> torch.Tensor:
        return values.to(torch.float64).masked_fill(~cards, 0.0).sum(-1)

    examples = torch.stack(
        [scored.sum(-1), total(correct, scored), total(nll, scored), total(brier, scored)]
        + [(labelled & ~scored).sum(-1), total(correct, labelled & ~scored)]
        + [total(violated, scored), total(ineligible, scored)]
    )
    bins = _calibration_bins(confidence, correct, scored)
    flat = torch.cat([examples.reshape(-1), bins.reshape(-1), excluded.reshape(1)])
    values = flat.to(torch.float64).cpu().numpy()
    batch = logits.shape[0]
    check_ownership_labels(values[:batch].sum(), values[-1])
    rows = values[: 8 * batch].reshape(8, batch)
    sums = rows.sum(axis=1)
    return {
        "unknown_count": float(sums[0]),
        "unknown_correct": float(sums[1]),
        "nll_sum": float(sums[2]),
        "brier_sum": float(sums[3]),
        "known_count": float(sums[4]),
        "known_correct": float(sums[5]),
        "constraint_violations": float(sums[6]),
        "ineligible_probability_sum": float(sums[7]),
        "calibration": values[8 * batch : -1].reshape(3, CALIBRATION_BINS),
        # Unknown cards, correct ones and summed loss of each example.
        "per_example": rows[:3].T,
    }


def masked_ownership_loss(
    logits: torch.Tensor,
    true_owners: torch.Tensor,
    unresolved_mask: torch.Tensor,
    unknown_owner_mask: torch.Tensor,
    constraints: torch.Tensor,
    eligible: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """The loss together with every measurement of the batch."""
    labels = (true_owners, unresolved_mask, unknown_owner_mask, constraints)
    loss, _checks = ownership_loss(logits, *labels)
    statistics = ownership_statistics(logits, *labels, eligible)
    unknown = statistics["unknown_count"]
    return loss, {
        **statistics,
        "nll": statistics["nll_sum"] / unknown,
        "brier": statistics["brier_sum"] / unknown,
        "ece": calibration_error(statistics["calibration"]),
        "unknown_accuracy": statistics["unknown_correct"] / unknown,
        "known_accuracy": statistics["known_correct"] / max(statistics["known_count"], 1),
    }
