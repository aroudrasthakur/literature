from __future__ import annotations

import math

import torch
from torch import nn

from literature_ai.contracts.actions import ActionCandidate
from literature_ai.contracts.catalog import CARD_COUNT, card_index, set_id_of
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.observation import PHASES
from literature_ai.contracts.outputs import FEATURE_COUNT
from literature_ai.contracts.seats import PLAYER_COUNT, seat_index
from literature_ai.models.config import ModelConfig

ACTION_KIND_INDEX = {
    "REQUEST_CARD": 0,
    "START_DECLARATION": 1,
    "SELECT_SET": 2,
    "SUBMIT_DECLARATION": 3,
    "SELECT_TEAMMATE": 4,
    "INITIATE_ENDGAME_VOTE": 5,
    "VOLUNTEER": 6,
    "CAST_VOTE": 7,
}
CANDIDATE_DIM = 8 + 9 + FEATURE_COUNT + 2
ACTOR_SCORING_VERSION = "candidate-request/1"
_CARD_SLOT = 8
_TARGET_SLOT = 9
_ASSIGNMENT_START = 11
_ASSIGNMENT_END = 17


def encode_candidate(
    candidate: ActionCandidate, features: torch.Tensor, scores: torch.Tensor
) -> torch.Tensor:
    pooled = features.mean(dim=(0, 1))
    values = torch.tensor(candidate_values(candidate), dtype=torch.float32)
    return torch.cat([values, pooled, scores])


def candidate_values(candidate: ActionCandidate) -> list[float]:
    """The part of the encoding that depends on the action alone."""
    kind = [0.0] * 8
    kind[ACTION_KIND_INDEX[candidate.kind]] = 1.0
    card = 0.0
    target = 0.0
    set_value = 0.0
    payload = candidate.payload
    if "cardId" in payload:
        card = card_index(str(payload["cardId"])) / 53.0
        set_value = (set_id_of(str(payload["cardId"])) - 1) / 8.0
    if "setId" in payload:
        set_value = (int(payload["setId"]) - 1) / 8.0
    target_id = (
        payload.get("targetId")
        or payload.get("teammateId")
        or payload.get("candidateId")
        or payload.get("target")
        or payload.get("teammate")
        or payload.get("candidate")
    )
    if isinstance(target_id, str):
        target = seat_index(target_id) / 5.0
    elif isinstance(target_id, int):
        target = target_id / 5.0
    assignment = [0.0] * 6
    if candidate.kind == "SUBMIT_DECLARATION":
        owners = []
        for item in payload.get("assignments", []):
            owner = item.get("ownerId", item.get("owner"))
            if isinstance(owner, str):
                owners.append(seat_index(owner) / 5.0)
            elif isinstance(owner, int):
                owners.append(owner / 5.0)
        for index, owner in enumerate(owners[:6]):
            assignment[index] = owner
    return [*kind, card, target, set_value, *assignment]


def request_candidate_context(
    card_repr: torch.Tensor,
    ownership: torch.Tensor,
    candidate_repr: torch.Tensor,
    candidate_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select the requested card embedding and observation-only ownership features.

    The existing candidate encoding carries normalized card and seat indices.
    Request actions never use declaration assignment slots, so six request
    features can occupy those slots without changing model parameter shapes.
    Non-request candidates retain their original encoding and pooled card context.
    Both absolute-seat legacy observations and ego-relative views keep their
    existing seat order; the candidate and ownership tensor use the same order.
    """
    request = (candidate_repr[..., ACTION_KIND_INDEX["REQUEST_CARD"]] > 0.5) & candidate_mask
    card = (candidate_repr[..., _CARD_SLOT].float() * (CARD_COUNT - 1)).round().long()
    seat = (candidate_repr[..., _TARGET_SLOT].float() * (PLAYER_COUNT - 1)).round().long()
    # Non-request and padded rows have no meaningful card / seat indices.
    card = torch.where(request, card, 0)
    seat = torch.where(request, seat, 0)
    card_index_tensor = card.unsqueeze(-1)
    selected_card = card_repr.gather(1, card_index_tensor.expand(-1, -1, card_repr.shape[-1]))
    card_context = torch.where(
        request.unsqueeze(-1), selected_card, card_repr.mean(dim=1, keepdim=True)
    )

    # Precision-sensitive log and entropy calculations stay in float32.
    distribution = ownership.float().gather(
        1, card_index_tensor.expand(-1, -1, PLAYER_COUNT)
    )
    target = distribution.gather(-1, seat.unsqueeze(-1)).squeeze(-1)
    target_mask = torch.nn.functional.one_hot(seat, PLAYER_COUNT).bool()
    alternative = distribution.masked_fill(target_mask, 0.0).amax(dim=-1)
    entropy = -(distribution * distribution.clamp_min(1e-8).log()).sum(-1)
    request_features = torch.stack(
        [
            target,
            alternative,
            entropy / math.log(PLAYER_COUNT),
            target - alternative,
            distribution.square().sum(-1),
            target.clamp_min(1e-8).log() / -math.log(1e-8),
        ],
        dim=-1,
    )
    # Preserve all action identity, score, and strategic-feature slots.
    # Declaration assignments remain exactly as encoded for non-requests.
    assignment = torch.where(
        request.unsqueeze(-1),
        request_features.to(candidate_repr.dtype),
        candidate_repr[..., _ASSIGNMENT_START:_ASSIGNMENT_END],
    )
    enriched = torch.cat(
        [
            candidate_repr[..., :_ASSIGNMENT_START],
            assignment,
            candidate_repr[..., _ASSIGNMENT_END:],
        ],
        dim=-1,
    )
    return card_context, enriched


class ActorNetwork(nn.Module):
    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        input_dim = (
            self.config.model_dim
            + self.config.model_dim
            + 54 * PLAYER_COUNT
            + 9 * 3
            + 6 * 9 * FEATURE_COUNT
            + len(PHASES)
            + 2
            + 1
            + CANDIDATE_DIM
        )
        self.scorer = nn.Sequential(
            nn.Linear(input_dim, self.config.actor_hidden_dim),
            nn.GELU(),
            nn.Linear(self.config.actor_hidden_dim, 1),
        )

    def forward(
        self,
        observation_repr: torch.Tensor,
        card_repr: torch.Tensor,
        ownership: torch.Tensor,
        set_beliefs: torch.Tensor,
        features: torch.Tensor,
        phase_one_hot: torch.Tensor,
        scores: torch.Tensor,
        difficulty: torch.Tensor,
        candidate_repr: torch.Tensor,
        candidate_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch, candidates, _ = candidate_repr.shape
        card_context, enriched = request_candidate_context(
            card_repr, ownership, candidate_repr, candidate_mask
        )
        context = torch.cat(
            [
                ownership.reshape(batch, -1),
                set_beliefs.reshape(batch, -1),
                features.reshape(batch, -1),
                phase_one_hot,
                scores,
                difficulty,
            ],
            dim=-1,
        )
        context = context.unsqueeze(1).expand(batch, candidates, context.shape[-1])
        observation = observation_repr.unsqueeze(1).expand(-1, candidates, -1)
        logits = self.scorer(
            torch.cat([observation, card_context, context, enriched], dim=-1)
        ).squeeze(-1)
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        logits = logits.masked_fill(~candidate_mask, -1e9)
        return logits


def masked_action_distribution(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mask.sum(dim=-1).eq(0).any():
        raise ContractError("cannot sample from an empty legal candidate set")
    masked = logits.masked_fill(~mask, -1e9)
    return torch.softmax(masked, dim=-1)


def select_action(
    probabilities: torch.Tensor, mask: torch.Tensor, deterministic: bool
) -> torch.Tensor:
    if deterministic:
        return torch.argmax(probabilities.masked_fill(~mask, -1.0), dim=-1)
    return torch.multinomial(probabilities, num_samples=1).squeeze(-1)
