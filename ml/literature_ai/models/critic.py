from __future__ import annotations

import torch
from torch import nn

from literature_ai.contracts.catalog import CARD_COUNT
from literature_ai.contracts.critic import CriticInput
from literature_ai.contracts.observation import PHASES
from literature_ai.contracts.seats import PLAYER_COUNT, seat_index
from literature_ai.models.config import ModelConfig
from literature_ai.models.embeddings import PHASE_INDEX

CRITIC_DIM = (
    PLAYER_COUNT * CARD_COUNT + CARD_COUNT + PLAYER_COUNT + 2 + len(PHASES) + PLAYER_COUNT + 1
)


def encode_critic_input(critic_input: CriticInput) -> torch.Tensor:
    critic_input.validate()
    hands = torch.zeros(PLAYER_COUNT, CARD_COUNT, dtype=torch.float32)
    from literature_ai.contracts.catalog import card_index

    for seat, hand in enumerate(critic_input.hands):
        for card_id in hand:
            hands[seat, card_index(card_id)] = 1.0
    owners = torch.tensor(
        [0.0 if owner < 0 else (owner + 1) / 6.0 for owner in critic_input.true_owners],
        dtype=torch.float32,
    )
    counts = torch.tensor(critic_input.card_counts, dtype=torch.float32) / 54.0
    scores = torch.tensor(critic_input.scores, dtype=torch.float32) / 5.0
    phase = torch.zeros(len(PHASES), dtype=torch.float32)
    phase[PHASE_INDEX[critic_input.phase_kind]] = 1.0
    actor = torch.zeros(PLAYER_COUNT, dtype=torch.float32)
    actor[seat_index(critic_input.acting_seat)] = 1.0
    difficulty = torch.tensor([critic_input.difficulty], dtype=torch.float32)
    return torch.cat([hands.reshape(-1), owners, counts, scores, phase, actor, difficulty])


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
