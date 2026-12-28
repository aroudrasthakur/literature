from __future__ import annotations

import torch
from torch import nn

from literature_ai.contracts.catalog import CARD_COUNT
from literature_ai.contracts.seats import PLAYER_COUNT
from literature_ai.models.config import ModelConfig
from literature_ai.models.embeddings import OBSERVATION_DIM, EventEmbedding, SinusoidalPosition


class OwnershipTransformer(nn.Module):
    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        self.config.validate()
        self.observation_encoder = nn.Sequential(
            nn.Linear(OBSERVATION_DIM, self.config.model_dim),
            nn.GELU(),
            nn.Linear(self.config.model_dim, self.config.model_dim),
            nn.GELU(),
        )
        self.event_embedding = EventEmbedding(self.config)
        self.card_queries = nn.Embedding(CARD_COUNT, self.config.model_dim)
        self.card_position = SinusoidalPosition(self.config.model_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.config.model_dim,
            nhead=self.config.attention_heads,
            dim_feedforward=self.config.feedforward_dim,
            dropout=self.config.dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=self.config.transformer_layers,
            enable_nested_tensor=False,
        )
        self.ownership_head = nn.Linear(self.config.model_dim, PLAYER_COUNT)
        self.empty_history = nn.Parameter(torch.zeros(1, 1, self.config.model_dim))

    def forward(
        self,
        observation_vectors: torch.Tensor,
        event_batch: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        batch = observation_vectors.shape[0]
        observation_token = self.observation_encoder(observation_vectors).unsqueeze(1)
        max_len = int(event_batch["max_len"].item())
        if max_len == 0:
            event_tokens = self.empty_history.expand(batch, 1, self.config.model_dim)
            event_padding = torch.zeros(
                batch, 1, dtype=torch.bool, device=observation_vectors.device
            )
        else:
            event_tokens = self.event_embedding(
                event_batch["event_types"],
                event_batch["cards"],
                event_batch["requesters"],
                event_batch["targets"],
                event_batch["actors"],
                event_batch["sets"],
                event_batch["outcomes"],
                event_batch["positions"],
                event_batch.get("extras"),
            )
            event_padding = event_batch["padding"]
        card_ids = torch.arange(CARD_COUNT, device=observation_vectors.device)
        card_tokens = self.card_queries(card_ids).unsqueeze(0).expand(batch, CARD_COUNT, -1)
        card_tokens = card_tokens + self.card_position(card_ids).unsqueeze(0)
        tokens = torch.cat([observation_token, event_tokens, card_tokens], dim=1)
        prefix = 1 + event_tokens.shape[1]
        padding = torch.cat(
            [
                torch.zeros(batch, 1, dtype=torch.bool, device=observation_vectors.device),
                event_padding,
                torch.zeros(batch, CARD_COUNT, dtype=torch.bool, device=observation_vectors.device),
            ],
            dim=1,
        )
        encoded = self.encoder(tokens, src_key_padding_mask=padding)
        card_repr = encoded[:, prefix:, :]
        logits = self.ownership_head(card_repr)
        return {
            "observation": encoded[:, 0, :],
            "card_representations": card_repr,
            "ownership_logits": logits,
        }


def count_parameters(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)
