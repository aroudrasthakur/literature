from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Iterable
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
from literature_ai.models.actor import ACTOR_SCORING_VERSION
from literature_ai.models.config import ModelConfig
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.reasoning.ownership_projection import ACTOR_OWNERSHIP_PROJECTION
from literature_ai.training.config import TrainingConfig, restore_rng_state
from literature_ai.training.production import FIXED_ON_RESUME as FIXED_PRODUCTION
from literature_ai.training.production import ProductionConfig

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
    """Write beside the target and swap, so that the old file stays valid until then."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        for wait in (0.1, 0.3, 1.0, 3.0, None):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                # On Windows a virus scanner or file sync can hold the old file for a moment.
                if wait is None:
                    raise
                time.sleep(wait)
    finally:
        temporary.unlink(missing_ok=True)


def check_outputs(config: TrainingConfig, names: Iterable[str]) -> None:
    """Refuse a run whose results could not be saved, before it does any work."""
    directory = Path(config.checkpoint_dir)
    if not config.allow_overwrite:
        existing = [name for name in names if (directory / name).exists()]
        if existing:
            raise ContractError(
                f"refusing to overwrite existing checkpoint: {directory / existing[0]}. "
                "Choose another checkpointDir, resume it, or set allowOverwrite"
            )
    for folder in (directory, Path(config.log_dir)):
        try:
            folder.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(dir=folder):
                pass
        except OSError as error:
            raise ContractError(f"output directory is not writable: {folder}") from error


# With any of these changed, a resumed run would not continue the run it came from.
FIXED_ON_RESUME = (
    "seed",
    "batchSize",
    "shuffleBuffer",
    "maxTrainRecords",
    "maxValidationRecords",
    "optimizer",
    "weightDecay",
    "learningRate",
    "actorLearningRate",
    "encoderLearningRate",
    "gradClip",
    "freezeBeliefEncoder",
)
# The same for the reinforcement learning stages, on top of the settings above.
RL_STAGES = ("mappo", "self_play", "joint_finetuning")
RL_FIXED_ON_RESUME = (
    "criticLearningRate",
    "gamma",
    "gaeLambda",
    "ppoClip",
    "entropyCoef",
    "valueCoef",
    "ppoEpochs",
    "auxBeliefCoef",
    "rewardConfig",
    "curriculumConfig",
    "maxDecisions",
    "maxTransitionsPerGame",
    "difficulty",
    "difficultyBySeat",
    "difficultyDistribution",
)
# Settings of these stages that older checkpoints do not have, with what they did.
RL_DEFAULTS = {"gamesPerUpdate": 1, "valueNormalization": "none", "valueScale": 100.0}


def check_resume(
    payload: dict[str, Any], config: TrainingConfig, fingerprints: dict[str, str | None]
) -> None:
    """Refuse to resume with other data or other settings than the checkpoint had."""
    saved, current = payload["trainingConfig"], config.to_dict()
    fixed = FIXED_ON_RESUME + (RL_FIXED_ON_RESUME if config.stage in RL_STAGES else ())
    changed = [name for name in fixed if name in saved and saved[name] != current[name]]
    if config.stage in RL_STAGES:
        changed += [
            name for name, old in RL_DEFAULTS.items() if saved.get(name, old) != current[name]
        ]
    before = ProductionConfig.from_dict(saved.get("production")).to_dict()
    after = current["production"]
    changed += [f"production.{name}" for name in FIXED_PRODUCTION if before[name] != after[name]]
    if changed:
        raise ContractError(f"cannot change {', '.join(changed)} when resuming")
    # Checkpoints from before fingerprints were stored cannot be compared.
    known = (payload.get("extras") or {}).get("dataFingerprints")
    if known is not None and known != fingerprints:
        different = [name for name in fingerprints if known.get(name) != fingerprints[name]]
        raise ContractError(f"the {' and '.join(different)} dataset changed since the checkpoint")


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
    imitation_optimizer: torch.optim.Optimizer | None = None,
    extras: dict[str, Any] | None = None,
    rng_state: dict[str, Any] | None = None,
    resume_boundary: str | None = None,
    replace_own: bool = False,
) -> None:
    """`replace_own` allows a run to renew a file that it wrote itself."""
    destination = Path(path)
    if destination.exists() and not (config.allow_overwrite or replace_own):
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
        "actorOwnershipProjection": ACTOR_OWNERSHIP_PROJECTION,
        "actorScoringVersion": ACTOR_SCORING_VERSION,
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
        "resumeBoundary": resume_boundary
        or ("completed_epoch" if config.stage in {"supervised", "imitation"} else "clean_rollout"),
        "freezeBeliefEncoder": config.freeze_belief_encoder,
        "jointEncoderTraining": config.joint_encoder_training,
    }
    if actor_optimizer is not None:
        payload["actorOptimizer"] = actor_optimizer.state_dict()
    if critic_optimizer is not None:
        payload["criticOptimizer"] = critic_optimizer.state_dict()
    if supervised_optimizer is not None:
        payload["supervisedOptimizer"] = supervised_optimizer.state_dict()
    if imitation_optimizer is not None:
        payload["imitationOptimizer"] = imitation_optimizer.state_dict()
    _atomic_save(destination, payload)


def validate_checkpoint_compatibility(
    payload: dict[str, Any],
    expected_stage: str | None = None,
    require_trusted: bool = False,
    expected_model_config: dict[str, Any] | None = None,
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
    del require_trusted
    if expected_model_config is not None and payload.get("modelConfig") != expected_model_config:
        raise ContractError("checkpoint architecture does not match the runtime model")
    if payload.get("modelSchemaVersion", MODEL_SCHEMA_VERSION) != MODEL_SCHEMA_VERSION:
        raise ContractError("checkpoint model schema does not match the runtime schema")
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
    if not file_path.is_file():
        raise ContractError(f"checkpoint path is not a local file: {file_path}")
    try:
        payload = torch.load(file_path, map_location="cpu", weights_only=False)
    except Exception as error:
        raise ContractError(f"checkpoint is corrupted: {file_path}") from error
    if not isinstance(payload, dict):
        raise ContractError("checkpoint payload must be a mapping")
    validate_checkpoint_compatibility(payload, expected_stage=expected_stage)
    return payload


def check_actor_ownership_semantics(payload: dict[str, Any]) -> None:
    """Old supervised weights are reusable; old actor policies need explicit retraining."""
    if payload.get("stage") in {"imitation", "mappo", "self_play", "joint_finetuning"}:
        if payload.get("actorOwnershipProjection") != ACTOR_OWNERSHIP_PROJECTION:
            raise ContractError(
                "actor ownership projection differs from checkpoint; "
                "initialize imitation from a supervised checkpoint"
            )
        if payload.get("actorScoringVersion") != ACTOR_SCORING_VERSION:
            raise ContractError(
                "actor scoring version differs from checkpoint; "
                "initialize imitation from a supervised checkpoint"
            )


def restore_training_checkpoint(
    path: str | Path,
    policy: TrainablePolicy,
    actor_optimizer: torch.optim.Optimizer | None = None,
    critic_optimizer: torch.optim.Optimizer | None = None,
    supervised_optimizer: torch.optim.Optimizer | None = None,
    imitation_optimizer: torch.optim.Optimizer | None = None,
    expected_stage: str | None = None,
    restore_optimizers: bool = True,
) -> dict[str, Any]:
    payload = load_training_checkpoint(path, expected_stage=expected_stage)
    check_actor_ownership_semantics(payload)
    saved_config = payload.get("modelConfig")
    if saved_config is not None and policy.config.to_dict() != saved_config:
        raise ContractError("checkpoint architecture does not match the loaded policy")
    policy.transformer.load_state_dict(payload["transformer"])
    policy.actor.load_state_dict(payload["actor"])
    policy.critic.load_state_dict(payload["critic"])
    if restore_optimizers:
        _restore_optimizer(actor_optimizer, payload, "actorOptimizer")
        _restore_optimizer(critic_optimizer, payload, "criticOptimizer")
        _restore_optimizer(supervised_optimizer, payload, "supervisedOptimizer")
        _restore_optimizer(imitation_optimizer, payload, "imitationOptimizer")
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
        _optimizer_to_device(optimizer)
    except (ValueError, KeyError) as error:
        raise ContractError(f"incompatible optimizer state for {key}") from error


def _optimizer_to_device(optimizer: torch.optim.Optimizer) -> None:
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if torch.is_tensor(value):
                state[key] = value.to(optimizer.param_groups[0]["params"][0].device)


def prune_checkpoints(
    directory: str | Path,
    keep: int,
    pattern: str = "*.pt",
    protected: set[str] | None = None,
) -> None:
    protected_paths = {str(Path(item).resolve()) for item in (protected or set())}
    paths = sorted(Path(directory).glob(pattern), key=lambda item: item.stat().st_mtime)
    extras = paths[:-keep] if keep < len(paths) else []
    for path in extras:
        if path.name.endswith(".snapshot.pt"):
            continue
        if str(path.resolve()) in protected_paths:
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
    snapshot.pop("imitationOptimizer", None)
    snapshot["immutableSnapshot"] = True
    snapshot["resumeBoundary"] = "historical_snapshot"
    _atomic_save(Path(destination), snapshot)


def checkpoint_sha256(path: str | Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json_atomic(path: str | Path, payload: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, default=str)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def require_finite_state(payload: dict[str, Any]) -> None:
    for part in ("transformer", "actor", "critic"):
        for name, value in payload[part].items():
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise ContractError(f"checkpoint holds a nonfinite value in {part}.{name}")


def recovery_checkpoints(directory: str | Path, stage: str) -> list[Path]:
    """The kept recovery checkpoints of a stage, newest first."""
    folder = Path(directory) / "recovery"
    found = []
    for path in folder.glob(f"{stage}-*.pt"):
        number = path.stem.removeprefix(f"{stage}-")
        if number.isdigit():
            found.append((int(number), path))
    return [path for _number, path in sorted(found, reverse=True)]


def keep_recovery_checkpoint(source: Path, stage: str, step: int, keep: int) -> Path:
    """Verify a finished checkpoint and keep a copy among the last `keep` of its stage."""
    require_finite_state(load_training_checkpoint(source))
    directory = source.parent
    folder = directory / "recovery"
    folder.mkdir(exist_ok=True)
    target = folder / f"{stage}-{step:010d}.pt"
    temporary = target.with_suffix(".pt.tmp")
    try:
        shutil.copyfile(source, temporary)
        if checkpoint_sha256(temporary) != checkpoint_sha256(source):
            raise ContractError("recovery checkpoint copy differs from its source")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    for old in recovery_checkpoints(directory, stage)[keep:]:
        old.unlink()
    return target


def latest_recovery_checkpoint(directory: str | Path, stage: str) -> Path:
    """The newest checkpoint of a stage that loads and holds finite weights."""
    root = Path(directory)
    # Joint fine-tuning runs the MAPPO loop and shares its file names.
    prefix = "mappo" if stage == "joint_finetuning" else stage
    candidates = [root / f"{prefix}-latest.pt", *recovery_checkpoints(root, prefix)]
    if prefix == "mappo":
        numbered = [
            path for path in root.glob("mappo-*.pt") if path.stem.removeprefix("mappo-").isdigit()
        ]
        candidates += sorted(
            numbered, key=lambda path: int(path.stem.removeprefix("mappo-")), reverse=True
        )
    candidates.append(root / f"{prefix}.pt")
    loaded: list[tuple[int, Path]] = []
    for path in candidates:
        if not path.is_file():
            continue
        try:
            payload = load_training_checkpoint(path, expected_stage=stage)
            require_finite_state(payload)
        except ContractError:
            continue
        extras = payload.get("extras") or {}
        step = (extras.get("observability") or {}).get("globalStep")
        loaded.append((int(payload["step"] if step is None else step), path))
    if not loaded:
        raise ContractError(f"no usable {stage} checkpoint in {root}")
    return max(loaded, key=lambda item: item[0])[1]
