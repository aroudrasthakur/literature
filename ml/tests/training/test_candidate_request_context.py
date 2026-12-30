from __future__ import annotations

import pytest
import torch
from literature_ai.contracts.actions import ActionCandidate
from literature_ai.contracts.catalog import CARD_COUNT, CARD_IDS
from literature_ai.contracts.seats import PLAYER_COUNT
from literature_ai.models.actor import (
    CANDIDATE_DIM,
    candidate_values,
    request_candidate_context,
)


def request(card: int, target: int) -> torch.Tensor:
    values = candidate_values(
        ActionCandidate(
            kind="REQUEST_CARD",
            payload={"type": "REQUEST_CARD", "cardId": CARD_IDS[card], "target": target},
        )
    )
    return torch.tensor(values + [0.0] * (CANDIDATE_DIM - len(values)))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_request_context_is_card_and_target_specific(dtype, device) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    cards = torch.arange(CARD_COUNT * 3, device=device, dtype=torch.float32)
    cards = cards.view(1, CARD_COUNT, 3).to(dtype).requires_grad_()
    owners = torch.zeros(1, CARD_COUNT, PLAYER_COUNT, device=device)
    owners[0, 8, 1] = 0.75
    owners[0, 8, 3] = 0.25
    owners[0, 10, 5] = 1.0
    owners.requires_grad_()
    declaration = torch.zeros(CANDIDATE_DIM)
    declaration[3] = 1.0
    declaration[11:17] = torch.linspace(0, 1, 6)
    candidates = torch.stack(
        [request(8, 1), request(8, 3), request(10, 5), declaration, request(8, 5)]
    ).unsqueeze(0).to(device=device, dtype=dtype)
    mask = torch.tensor([[True, True, True, True, False]], device=device)

    selected, enriched = request_candidate_context(cards, owners, candidates, mask)
    assert selected.shape == (1, 5, 3)
    assert enriched.shape == candidates.shape
    assert torch.isfinite(selected).all()
    assert torch.isfinite(enriched).all()
    torch.testing.assert_close(selected[0, :2], cards[0, 8].expand(2, -1))
    torch.testing.assert_close(selected[0, 2], cards[0, 10])
    torch.testing.assert_close(selected[0, 3:], cards.mean(1).expand(2, -1))
    assert enriched[0, 0, 11].item() == 0.75
    assert enriched[0, 1, 11].item() == 0.25
    assert enriched[0, 2, 11].item() == 1.0
    assert enriched[0, 0, 12].item() == 0.25
    assert enriched[0, 1, 12].item() == 0.75
    assert enriched[0, 2, 13].item() == 0.0
    torch.testing.assert_close(enriched[0, 3:], candidates[0, 3:])
    torch.testing.assert_close(enriched[..., :11], candidates[..., :11])
    torch.testing.assert_close(enriched[..., 17:], candidates[..., 17:])

    # Candidate order does not affect which card or player is selected.
    permutation = torch.tensor([2, 4, 3, 0, 1], device=device)
    reordered = request_candidate_context(
        cards, owners, candidates[:, permutation], mask[:, permutation]
    )
    torch.testing.assert_close(reordered[0], selected[:, permutation])
    torch.testing.assert_close(reordered[1], enriched[:, permutation])

    # Backpropagation remains possible during joint encoder fine-tuning.
    (selected.float().sum() + enriched.float().sum()).backward()
    assert cards.grad is not None and torch.isfinite(cards.grad).all()
    assert owners.grad is not None and torch.isfinite(owners.grad).all()
