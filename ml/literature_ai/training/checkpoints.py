from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import torch

from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.memory import MemoryConfig
from literature_ai.contracts.version import (
    FEATURE_SCHEMA_VERSION,
    MEMORY_SCHEMA_VERSION,
    MODEL_SCHEMA_VERSION,
    RULESET_ID,
    RULESET_VERSION,
)
from literature_ai.models.config import ModelConfig
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training.config import TrainingConfig, restore_rng_state

TRAINING_CHECKPOINT_VERSION = 2
REQUIRED_CHECKPOINT_KEYS = (
    "checkpointVersion",
    "modelConfig",
    "trainingConfig",
    "transformer",
    "actor",
    "critic",
    "rulesetVersion",
    "featureSchemaVersion",
    "step",
    "policyVersion",
    "stage",
)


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


def _atomic_save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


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
    destination = Path(path)
    if destination.exists() and not config.allow_overwrite:
        raise ContractError(f"refusing to overwrite existing checkpoint: {destination}")
    extras = extras or {}
    payload: dict[str, Any] = {
        "checkpointVersion": TRAINING_CHECKPOINT_VERSION,
        "modelConfig": model_config.to_dict(),
        "trainingConfig": config.to_dict(),
        "memoryConfig": {
            "schemaVersion": MemoryConfig().schema_version,
            "saturationEnabled": MemoryConfig().saturation_enabled,
        },
        "featureSchemaVersion": FEATURE_SCHEMA_VERSION,
        "memorySchemaVersion": MEMORY_SCHEMA_VERSION,
        "modelSchemaVersion": MODEL_SCHEMA_VERSION,
        "rewardConfig": config.reward_config,
        "curriculumConfig": config.curriculum_config,
        "rulesetId": RULESET_ID,
        "rulesetVersion": RULESET_VERSION,
        "engineCommit": engine_commit(),
        "step": step,
        "epoch": extras.get("epoch", step),
        "stage": config.stage,
        "policyVersion": policy_version,
        "transformer": policy.transformer.state_dict(),
        "actor": policy.actor.state_dict(),
        "critic": policy.critic.state_dict(),
        "rng": rng_state
        or {
            "torch": torch.get_rng_state(),
        },
        "datasetManifest": extras.get("datasetManifest", config.dataset_path),
        "splitManifest": extras.get("splitManifest"),
        "population": extras.get("population", []),
        "curriculumState": extras.get("curriculumState", {}),
        "experimentMetadata": {
            "experimentId": config.experiment_id,
            "initializationMode": config.initialization_mode,
            "seed": config.seed,
        },
        "extras": extras,
        "resumeBoundary": "clean_rollout",
        "trusted": True,
    }
    if actor_optimizer is not None:
        payload["actorOptimizer"] = actor_optimizer.state_dict()
    if critic_optimizer is not None:
        payload["criticOptimizer"] = critic_optimizer.state_dict()
    if supervised_optimizer is not None:
        payload["supervisedOptimizer"] = supervised_optimizer.state_dict()
    _atomic_save(destination, payload)


def validate_checkpoint_compatibility(
    payload: dict[str, Any],
    expected_stage: str | None = None,
    require_trusted: bool = True,
) -> None:
    version = payload.get("checkpointVersion")
    required = REQUIRED_CHECKPOINT_KEYS
    if version == 1:
        required = tuple(key for key in REQUIRED_CHECKPOINT_KEYS if key != "stage")
    missing = [key for key in required if key not in payload]
    if missing:
        raise ContractError(f"checkpoint is missing required fields: {missing}")
    if version not in {1, TRAINING_CHECKPOINT_VERSION}:
        raise ContractError("unsupported training checkpoint version")
    if payload.get("rulesetVersion") != RULESET_VERSION:
        raise ContractError("checkpoint ruleset does not match the engine ruleset")
    if payload.get("featureSchemaVersion") != FEATURE_SCHEMA_VERSION:
        raise ContractError("checkpoint feature schema does not match the runtime schema")
    if payload.get("memorySchemaVersion", MEMORY_SCHEMA_VERSION) != MEMORY_SCHEMA_VERSION:
        raise ContractError("checkpoint memory schema does not match the runtime schema")
    if require_trusted and payload.get("trusted") is False:
        raise ContractError("refusing to load an untrusted checkpoint")
    if expected_stage is not None and payload.get("stage") not in {None, expected_stage}:
        if payload.get("checkpointVersion") == TRAINING_CHECKPOINT_VERSION:
            raise ContractError(
                f"checkpoint stage {payload.get('stage')} is incompatible with {expected_stage}"
            )


def load_training_checkpoint(
    path: str | Path,
    expected_stage: str | None = None,
) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.exists():
        raise ContractError(f"checkpoint is missing: {file_path}")
    payload = torch.load(file_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ContractError("checkpoint payload must be a mapping")
    validate_checkpoint_compatibility(payload, expected_stage=expected_stage)
    return payload


def restore_training_checkpoint(
    path: str | Path,
    policy: TrainablePolicy,
    actor_optimizer: torch.optim.Optimizer | None = None,
    critic_optimizer: torch.optim.Optimizer | None = None,
    supervised_optimizer: torch.optim.Optimizer | None = None,
    expected_stage: str | None = None,
    restore_optimizers: bool = True,
) -> dict[str, Any]:
    payload = load_training_checkpoint(path, expected_stage=expected_stage)
    policy.transformer.load_state_dict(payload["transformer"])
    policy.actor.load_state_dict(payload["actor"])
    policy.critic.load_state_dict(payload["critic"])
    if restore_optimizers:
        _restore_optimizer(actor_optimizer, payload, "actorOptimizer")
        _restore_optimizer(critic_optimizer, payload, "criticOptimizer")
        _restore_optimizer(supervised_optimizer, payload, "supervisedOptimizer")
    if payload.get("rng"):
        restore_rng_state(payload["rng"])
    return payload


def _restore_optimizer(
    optimizer: torch.optim.Optimizer | None,
    payload: dict[str, Any],
    key: str,
) -> None:
    if optimizer is None or key not in payload:
        return
    try:
        optimizer.load_state_dict(payload[key])
    except (ValueError, KeyError) as error:
        raise ContractError(f"incompatible optimizer state for {key}") from error


def prune_checkpoints(directory: str | Path, keep: int, pattern: str = "*.pt") -> None:
    paths = sorted(Path(directory).glob(pattern), key=lambda item: item.stat().st_mtime)
    extras = paths[:-keep] if keep < len(paths) else []
    for path in extras:
        if path.name.endswith(".snapshot.pt"):
            continue
        path.unlink()


def snapshot_policy_checkpoint(
    source: str | Path,
    destination: str | Path,
) -> None:
    payload = load_training_checkpoint(source)
    snapshot = dict(payload)
    snapshot.pop("actorOptimizer", None)
    snapshot.pop("criticOptimizer", None)
    snapshot.pop("supervisedOptimizer", None)
    snapshot["immutableSnapshot"] = True
    snapshot["resumeBoundary"] = "historical_snapshot"
    _atomic_save(Path(destination), snapshot)
