from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import torch

from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.memory import MemoryConfig
from literature_ai.contracts.version import FEATURE_SCHEMA_VERSION, RULESET_ID, RULESET_VERSION
from literature_ai.models.config import ModelConfig
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training.config import TrainingConfig

TRAINING_CHECKPOINT_VERSION = 1


def engine_commit() -> str:
    repo_root = Path(__file__).resolve().parents[3]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return "unknown"
    if result.returncode != 0:
        return "unknown"
    return result.stdout.strip()


def save_training_checkpoint(
    path: str | Path,
    policy: TrainablePolicy,
    config: TrainingConfig,
    model_config: ModelConfig,
    step: int,
    policy_version: str,
    actor_optimizer: torch.optim.Optimizer | None = None,
    critic_optimizer: torch.optim.Optimizer | None = None,
    supervised_optimizer: torch.optim.Optimizer | None = None,
    extras: dict[str, Any] | None = None,
    rng_state: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "checkpointVersion": TRAINING_CHECKPOINT_VERSION,
        "modelConfig": model_config.to_dict(),
        "trainingConfig": config.to_dict(),
        "memoryConfig": {"schemaVersion": MemoryConfig().schema_version},
        "featureSchemaVersion": FEATURE_SCHEMA_VERSION,
        "rewardConfig": config.reward_config,
        "curriculumConfig": config.curriculum_config,
        "rulesetId": RULESET_ID,
        "rulesetVersion": RULESET_VERSION,
        "engineCommit": engine_commit(),
        "step": step,
        "policyVersion": policy_version,
        "transformer": policy.transformer.state_dict(),
        "actor": policy.actor.state_dict(),
        "critic": policy.critic.state_dict(),
        "rng": rng_state
        or {
            "torch": torch.get_rng_state(),
        },
        "datasetManifest": config.dataset_path,
        "population": (extras or {}).get("population", []),
        "curriculumState": (extras or {}).get("curriculumState", {}),
        "extras": extras or {},
        "resumeBoundary": "clean_rollout",
    }
    if actor_optimizer is not None:
        payload["actorOptimizer"] = actor_optimizer.state_dict()
    if critic_optimizer is not None:
        payload["criticOptimizer"] = critic_optimizer.state_dict()
    if supervised_optimizer is not None:
        payload["supervisedOptimizer"] = supervised_optimizer.state_dict()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, Path(path))


def load_training_checkpoint(path: str | Path) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("checkpointVersion") != TRAINING_CHECKPOINT_VERSION:
        raise ContractError("unsupported training checkpoint version")
    if payload.get("rulesetVersion") != RULESET_VERSION:
        raise ContractError("checkpoint ruleset does not match the engine ruleset")
    return payload


def restore_training_checkpoint(
    path: str | Path,
    policy: TrainablePolicy,
    actor_optimizer: torch.optim.Optimizer | None = None,
    critic_optimizer: torch.optim.Optimizer | None = None,
    supervised_optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, Any]:
    payload = load_training_checkpoint(path)
    policy.transformer.load_state_dict(payload["transformer"])
    policy.actor.load_state_dict(payload["actor"])
    policy.critic.load_state_dict(payload["critic"])
    if actor_optimizer is not None and "actorOptimizer" in payload:
        actor_optimizer.load_state_dict(payload["actorOptimizer"])
    if critic_optimizer is not None and "criticOptimizer" in payload:
        critic_optimizer.load_state_dict(payload["criticOptimizer"])
    if supervised_optimizer is not None and "supervisedOptimizer" in payload:
        supervised_optimizer.load_state_dict(payload["supervisedOptimizer"])
    if "torch" in payload.get("rng", {}):
        torch.set_rng_state(payload["rng"]["torch"])
    return payload
