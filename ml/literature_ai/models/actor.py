from __future__ import annotations

import torch
from torch import nn

from literature_ai.contracts.actions import ActionCandidate
from literature_ai.contracts.catalog import card_index, set_id_of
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
        context = torch.cat(
            [
                observation_repr,
                card_repr.mean(dim=1),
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
        logits = self.scorer(torch.cat([context, candidate_repr], dim=-1)).squeeze(-1)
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
