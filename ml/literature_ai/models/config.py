from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.version import MODEL_SCHEMA_VERSION


@dataclass(frozen=True)
class ModelConfig:
    schema_version: int = MODEL_SCHEMA_VERSION
    card_embedding_dim: int = 32
    seat_embedding_dim: int = 16
    event_embedding_dim: int = 64
    model_dim: int = 128
    transformer_layers: int = 2
    attention_heads: int = 4
    feedforward_dim: int = 256
    actor_hidden_dim: int = 128
    critic_hidden_dim: int = 128
    dropout: float = 0.0

    def validate(self) -> None:
        if self.schema_version != MODEL_SCHEMA_VERSION:
            raise ContractError("unsupported model schema version")
        if self.model_dim % self.attention_heads != 0:
            raise ContractError("model dimension must be divisible by attention heads")

    def to_dict(self) -> dict[str, int | float]:
        payload = asdict(self)
        return {
            "schemaVersion": payload["schema_version"],
            "cardEmbeddingDim": payload["card_embedding_dim"],
            "seatEmbeddingDim": payload["seat_embedding_dim"],
            "eventEmbeddingDim": payload["event_embedding_dim"],
            "modelDim": payload["model_dim"],
            "transformerLayers": payload["transformer_layers"],
            "attentionHeads": payload["attention_heads"],
            "feedforwardDim": payload["feedforward_dim"],
            "actorHiddenDim": payload["actor_hidden_dim"],
            "criticHiddenDim": payload["critic_hidden_dim"],
            "dropout": payload["dropout"],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> ModelConfig:
        config = cls(
            schema_version=int(payload.get("schemaVersion", MODEL_SCHEMA_VERSION)),
            card_embedding_dim=int(payload.get("cardEmbeddingDim", 32)),
            seat_embedding_dim=int(payload.get("seatEmbeddingDim", 16)),
            event_embedding_dim=int(payload.get("eventEmbeddingDim", 64)),
            model_dim=int(payload.get("modelDim", 128)),
            transformer_layers=int(payload.get("transformerLayers", 2)),
            attention_heads=int(payload.get("attentionHeads", 4)),
            feedforward_dim=int(payload.get("feedforwardDim", 256)),
            actor_hidden_dim=int(payload.get("actorHiddenDim", 128)),
            critic_hidden_dim=int(payload.get("criticHiddenDim", 128)),
            dropout=float(payload.get("dropout", 0.0)),
        )
        config.validate()
        return config

    @classmethod
    def load(cls, path: str | Path) -> ModelConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
