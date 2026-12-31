from __future__ import annotations

import torch
from torch import nn

from literature_ai.contracts.catalog import CARD_COUNT, card_index
from literature_ai.contracts.critic import CriticInput
from literature_ai.contracts.observation import PHASES
from literature_ai.contracts.seats import PLAYER_COUNT, seat_index
from literature_ai.models.config import ModelConfig
from literature_ai.models.embeddings import PHASE_INDEX

CRITIC_DIM = (
    PLAYER_COUNT * CARD_COUNT + CARD_COUNT + PLAYER_COUNT + 2 + len(PHASES) + PLAYER_COUNT + 1
)


def encode_critic_input(critic_input: CriticInput) -> torch.Tensor:
    """Hands, owners, card counts, scores, phase, acting seat and difficulty, in this order."""
    critic_input.validate()
    # A plain list is filled much faster than single elements of a tensor.
    hands = [0.0] * (PLAYER_COUNT * CARD_COUNT)
    for seat, hand in enumerate(critic_input.hands):
        for card_id in hand:
            hands[seat * CARD_COUNT + card_index(card_id)] = 1.0
    phase = [0.0] * len(PHASES)
    phase[PHASE_INDEX[critic_input.phase_kind]] = 1.0
    actor = [0.0] * PLAYER_COUNT
    actor[seat_index(critic_input.acting_seat)] = 1.0
    return torch.tensor(
        [
            *hands,
            *(0.0 if owner < 0 else (owner + 1) / 6.0 for owner in critic_input.true_owners),
            *(count / 54.0 for count in critic_input.card_counts),
            *(score / 5.0 for score in critic_input.scores),
            *phase,
            *actor,
            critic_input.difficulty,
        ],
        dtype=torch.float32,
    )


class CriticNetwork(nn.Module):
    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        self.network = nn.Sequential(
            nn.Linear(CRITIC_DIM, self.config.critic_hidden_dim),
            nn.GELU(),
            nn.Linear(self.config.critic_hidden_dim, self.config.critic_hidden_dim),
            nn.GELU(),
            nn.Linear(self.config.critic_hidden_dim, 1),
        )

    def forward(self, critic_vectors: torch.Tensor) -> torch.Tensor:
        return self.network(critic_vectors)
