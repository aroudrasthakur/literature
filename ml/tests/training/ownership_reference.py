"""The per-card ownership loss that training used before it was vectorized.

It is slow but easy to check by eye, so the tests and the benchmark compare the
current loss, its gradients and its metrics with it.
"""

from __future__ import annotations

import torch
from literature_ai.contracts.errors import ContractError
from literature_ai.reasoning.constraints import IMPOSSIBLE


def reference_ownership_loss(
    logits: torch.Tensor,
    true_owners: torch.Tensor,
    unresolved_mask: torch.Tensor,
    unknown_owner_mask: torch.Tensor,
    constraints: torch.Tensor,
    eligible: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Mean negative log-likelihood per unknown, unresolved card of the batch.

    `constraints` mask the prediction. `eligible` only measures it, and defaults
    to the seats that the constraints allow.
    """
    batch, cards, _seats = logits.shape
    losses = []
    unknown_correct = 0
    unknown_total = 0
    known_correct = 0
    known_total = 0
    nll_values = []
    brier_values = []
    confidences: list[float] = []
    corrects: list[int] = []
    per_example: list[tuple[int, int, float]] = []
    for batch_index in range(batch):
        first_value, first_correct = len(nll_values), unknown_correct
        for card in range(cards):
            if not bool(unresolved_mask[batch_index, card]):
                continue
            owner = int(true_owners[batch_index, card])
            if owner < 0:
                continue
            if int(constraints[batch_index, card, owner]) == IMPOSSIBLE:
                raise ContractError(
                    "sound constraint excluded the true owner; data or reasoning error"
                )
            row = logits[batch_index, card]
            impossible = constraints[batch_index, card] == IMPOSSIBLE
            masked = row.masked_fill(impossible, -1e9)
            log_probs = torch.log_softmax(masked, dim=-1)
            nll = -log_probs[owner]
            probs = log_probs.exp()
            target = torch.zeros_like(probs)
            target[owner] = 1.0
            brier = torch.sum((probs - target) ** 2)
            predicted = int(torch.argmax(masked))
            if bool(unknown_owner_mask[batch_index, card]):
                losses.append(nll)
                nll_values.append(float(nll.detach()))
                brier_values.append(float(brier.detach()))
                unknown_total += 1
                unknown_correct += int(predicted == owner)
                confidences.append(float(probs[predicted].detach()))
                corrects.append(int(predicted == owner))
            else:
                known_total += 1
                known_correct += int(predicted == owner)
        values = nll_values[first_value:]
        per_example.append((len(values), unknown_correct - first_correct, sum(values)))
    if not losses:
        raise ContractError("supervised batch has no unknown unresolved labels")
    loss = torch.stack(losses).mean()
    scored = unresolved_mask & unknown_owner_mask & (true_owners >= 0)
    allowed = (constraints != IMPOSSIBLE if eligible is None else eligible)[scored]
    probabilities = torch.softmax(logits.detach()[scored], dim=-1)
    top = probabilities.argmax(dim=-1, keepdim=True)
    metrics = {
        "nll": float(sum(nll_values) / max(len(nll_values), 1)),
        "brier": float(sum(brier_values) / max(len(brier_values), 1)),
        "unknown_accuracy": unknown_correct / max(unknown_total, 1),
        "known_accuracy": known_correct / max(known_total, 1),
        "unknown_count": float(unknown_total),
        "known_count": float(known_total),
        "nll_sum": float(sum(nll_values)),
        "brier_sum": float(sum(brier_values)),
        "unknown_correct": float(unknown_correct),
        "known_correct": float(known_correct),
        "confidences": confidences,
        "corrects": corrects,
        "per_example": per_example,
        "constraint_violations": float((~allowed.gather(-1, top)).sum()),
        "ineligible_probability_sum": float((probabilities * ~allowed).sum()),
    }
    return loss, metrics
