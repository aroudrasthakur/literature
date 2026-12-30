"""Observation-only ownership projection shared by actor input paths."""

from __future__ import annotations

import torch

from literature_ai.contracts.catalog import CARD_COUNT
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.seats import PLAYER_COUNT

ACTOR_OWNERSHIP_PROJECTION = "visible-eligibility/1"


def projected_log_ownership(logits: torch.Tensor, eligible: torch.Tensor) -> torch.Tensor:
    """Normalize eligible logits; an all-false (settled card) row has zero mass.

    Eligibility must be derived from authorized observations, never owner labels.
    Mask before normalization, rather than renormalizing rounded probabilities.
    """
    if (
        logits.ndim != 3
        or logits.shape[-2:] != (CARD_COUNT, PLAYER_COUNT)
        or logits.shape != eligible.shape
        or eligible.dtype != torch.bool
    ):
        raise ContractError("ownership projection requires matching [B, 54, 6] logits and mask")
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    valid_row = eligible.any(dim=-1, keepdim=True)
    masked = logits.masked_fill(~eligible, -torch.inf)
    # log_softmax(-inf, ..., -inf) is undefined. Use a harmless row for
    # normalization and then restore the zero-mass result.
    safe = torch.where(valid_row, masked, torch.zeros_like(masked))
    return torch.log_softmax(safe, dim=-1).masked_fill(~eligible, -torch.inf)


def project_ownership(logits: torch.Tensor, eligible: torch.Tensor) -> torch.Tensor:
    """Exact zero probability for ineligible seats, including settled rows."""
    return projected_log_ownership(logits, eligible).exp()
