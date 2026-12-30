from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from literature_ai.contracts.errors import ContractError
from literature_ai.models.actor import ACTOR_SCORING_VERSION, ActorNetwork
from literature_ai.models.config import ModelConfig
from literature_ai.models.critic import CriticNetwork
from literature_ai.models.transformer import OwnershipTransformer


def save_checkpoint(
    path: str | Path,
    transformer: OwnershipTransformer,
    actor: ActorNetwork,
    critic: CriticNetwork,
    config: ModelConfig,
) -> None:
    payload: dict[str, Any] = {
        "config": config.to_dict(),
        "actorScoringVersion": ACTOR_SCORING_VERSION,
        "transformer": transformer.state_dict(),
        "actor": actor.state_dict(),
        "critic": critic.state_dict(),
    }
    torch.save(payload, Path(path))


def load_checkpoint(
    path: str | Path,
) -> tuple[OwnershipTransformer, ActorNetwork, CriticNetwork, ModelConfig]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("actorScoringVersion") != ACTOR_SCORING_VERSION:
        raise ContractError("actor scoring version differs from inference checkpoint")
    config = ModelConfig.from_dict(payload["config"])
    transformer = OwnershipTransformer(config)
    actor = ActorNetwork(config)
    critic = CriticNetwork(config)
    transformer.load_state_dict(payload["transformer"])
    actor.load_state_dict(payload["actor"])
    critic.load_state_dict(payload["critic"])
    transformer.eval()
    actor.eval()
    critic.eval()
    return transformer, actor, critic, config
