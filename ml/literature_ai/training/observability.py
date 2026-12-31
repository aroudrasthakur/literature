"""Observability settings, and the allowlists that decide what may leave this machine.

Everything is written to the local JSONL log. Only names listed here are uploaded.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from literature_ai.contracts.errors import ContractError

WANDB_MODES = ("disabled", "offline", "online")
RESUME_MODES = ("new", "continue")
OBSERVABILITY_FIELDS = {
    "wandbMode",
    "project",
    "entity",
    "runName",
    "logEverySteps",
    "systemEverySeconds",
    "resume",
    "initTimeoutSeconds",
}
_LABEL = re.compile(r"[\w][\w .+=-]{0,127}")
_API_KEY = re.compile(r"[0-9a-f]{40}|wandb_v\d+_\w+", re.IGNORECASE)
# Dataset master seeds and split salts are 256-bit hexadecimal strings.
_GENERATION_SEED = re.compile(r"[0-9a-f]{64}", re.IGNORECASE)


def reject_generation_seed(name: str, value: str) -> None:
    """Names end up in logs, checkpoints and W&B, so a seed must never be one."""
    if _GENERATION_SEED.search(value):
        raise ContractError(f"{name} looks like a dataset generation seed")


@dataclass(frozen=True)
class ObservabilityConfig:
    wandb_mode: str = "disabled"
    project: str = "literature-ai"
    entity: str | None = None
    run_name: str | None = None
    log_every_steps: int = 10
    system_every_seconds: float = 15.0
    resume: str = "new"
    init_timeout_seconds: float = 30.0

    def validate(self) -> None:
        if self.wandb_mode not in WANDB_MODES:
            raise ContractError(f"wandbMode must be one of {WANDB_MODES}")
        if self.resume not in RESUME_MODES:
            raise ContractError(f"observability resume must be one of {RESUME_MODES}")
        if self.log_every_steps < 1:
            raise ContractError("logEverySteps must be positive")
        if not math.isfinite(self.system_every_seconds) or self.system_every_seconds < 0:
            raise ContractError("systemEverySeconds cannot be negative; 0 turns it off")
        if not math.isfinite(self.init_timeout_seconds) or self.init_timeout_seconds <= 0:
            raise ContractError("initTimeoutSeconds must be positive")
        for name, value in (
            ("project", self.project),
            ("entity", self.entity),
            ("runName", self.run_name),
        ):
            if value is None:
                continue
            # The value is left out of the message, in case it is a pasted key.
            if _API_KEY.fullmatch(value):
                raise ContractError(f"{name} looks like an API key; use WANDB_API_KEY instead")
            reject_generation_seed(name, value)
            if not _LABEL.fullmatch(value):
                raise ContractError(f"{name} must be a short plain name, not a path or URL")

    def to_dict(self) -> dict[str, Any]:
        return {
            "wandbMode": self.wandb_mode,
            "project": self.project,
            "entity": self.entity,
            "runName": self.run_name,
            "logEverySteps": self.log_every_steps,
            "systemEverySeconds": self.system_every_seconds,
            "resume": self.resume,
            "initTimeoutSeconds": self.init_timeout_seconds,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> ObservabilityConfig:
        values = dict(payload or {})
        unknown = sorted(set(values) - OBSERVABILITY_FIELDS)
        if unknown:
            raise ContractError(f"unknown observability fields: {unknown}")
        defaults = cls()
        config = cls(
            wandb_mode=str(values.get("wandbMode", defaults.wandb_mode)),
            project=str(values.get("project", defaults.project)),
            entity=values.get("entity"),
            run_name=values.get("runName"),
            log_every_steps=int(values.get("logEverySteps", defaults.log_every_steps)),
            system_every_seconds=float(
                values.get("systemEverySeconds", defaults.system_every_seconds)
            ),
            resume=str(values.get("resume", defaults.resume)),
            init_timeout_seconds=float(
                values.get("initTimeoutSeconds", defaults.init_timeout_seconds)
            ),
        )
        config.validate()
        return config


UPLOADED_METRICS = frozenset(
    f"{namespace}/{name}"
    for namespace, names in {
        "train": (
            "loss epoch_loss learning_rate grad_norm nonfinite_losses nonfinite_gradients "
            "effective_batch_size skipped_updates"
        ),
        "data": "records_consumed epoch_completion padding_overhead mean_history_length",
        "validation": ("loss best_loss loss_gap early_stopping_stale early_stopped records games"),
        "ownership": (
            "nll unknown_accuracy known_accuracy brier ece unknown_cards known_cards "
            "constraint_violation_rate ineligible_probability "
            "uniform_baseline_nll uniform_baseline_accuracy uniform_baseline_brier "
            "projected_nll projected_brier projected_ece projected_unknown_accuracy "
            "projected_known_accuracy projected_constraint_violation_rate "
            "projected_ineligible_probability projected_normalization_max_error "
            "projected_nonfinite_count"
        ),
        "imitation": (
            "train_accuracy train_entropy action_accuracy policy_entropy legal_action_compliance"
        ),
        "mappo": (
            "update actor_loss critic_loss total_loss entropy approx_kl clip_fraction ratio_mean "
            "explained_variance actor_grad_norm critic_grad_norm actor_learning_rate "
            "critic_learning_rate team_reward_a team_reward_b decisions completed_games "
            "truncated_games timeouts illegal_actions difficulty_mean difficulty_min "
            "difficulty_max games transitions truncation_rate game_length_mean game_length_max "
            "mean_episode_reward return_mean return_std advantage_std value_center value_spread "
            "memory_retention environments inference_batch_size"
        ),
        "self_play": (
            "policy_version win_rate decided_games current_seats population_size "
            "population_checkpoints snapshots opponents_current opponents_random "
            "opponents_checkpoint opponents_heuristic"
        ),
        "evaluation": (
            "win_rate win_rate_low win_rate_high matches completed truncated failed "
            "completion_rate truncation_rate request_success_rate declaration_accuracy "
            "average_sets_won average_sets_lost average_set_difference "
            "average_completed_game_length average_decisions average_retained_events "
            "average_memory_retention illegal_action_rate "
            "timeout_frequency inference_latency_seconds wall_clock_seconds"
        ),
        "system": (
            "cpu_percent process_cpu_percent ram_percent ram_used_gb process_ram_gb gpu_percent "
            "gpu_temperature_c gpu_allocated_mb gpu_reserved_mb gpu_peak_allocated_mb "
            "gpu_peak_reserved_mb"
        ),
        "performance": (
            "samples_per_second steps_per_second step_seconds data_seconds forward_seconds "
            "loss_seconds backward_seconds optimizer_seconds epoch_seconds validation_seconds "
            "rollout_seconds update_seconds decisions_per_second transitions_per_second "
            "games_per_minute bridge_seconds inference_seconds elapsed_seconds eta_seconds"
        ),
        "checkpoints": (
            "size_mb save_seconds step epoch validation_loss created_unix last_step age_seconds "
            "remote_backup_enabled remote_backup_available remote_backup_failures "
            "remote_backup_age_seconds remote_backup_step"
        ),
    }.items()
    for name in names.split()
)
_UPLOADED_BREAKDOWNS = re.compile(
    r"ownership/by_difficulty/\d{1,3}/(nll|unknown_accuracy|examples)"
    r"|ownership/by_history/\d{3}-(\d{3}|up)/(nll|unknown_accuracy|examples)"
    r"|imitation/by_action/[A-Z_]{1,40}/(accuracy|count|nll)"
)
UPLOADED_METADATA = frozenset(
    (
        "runId stage experimentId device deterministic batchSize learningRate actorLearningRate "
        "criticLearningRate encoderLearningRate weightDecay optimizer gradClip supervisedEpochs "
        "earlyStoppingPatience gamma gaeLambda ppoClip entropyCoef valueCoef ppoEpochs "
        "auxBeliefCoef freezeBeliefEncoder jointEncoderTraining rewardConfig curriculumConfig "
        "validationFraction maxDecisions maxUpdates maxGames maxTransitionsPerGame "
        "wallClockSeconds cpuThreads difficulty initializationMode rulesetId rulesetVersion "
        "modelSchemaVersion memorySchemaVersion featureSchemaVersion trainingSeed gitCommit "
        "gitDirty datasetSchema trainingViewSchema datasetFingerprint trainRecords "
        "validationRecords trainGames validationGames imitationRecordsSeen "
        "trainRecordsEligible validationRecordsEligible maxTrainRecords maxValidationRecords "
        "shuffleBuffer dataWorkers prefetchChunks pinMemory "
        "imitationRecordsEligible ownershipRecordsSeen ownershipRecordsEligible "
        "parameterCount evaluationProfile evaluationMode "
        "model.cardEmbeddingDim model.seatEmbeddingDim model.eventEmbeddingDim model.modelDim "
        "model.transformerLayers model.attentionHeads model.feedforwardDim model.actorHiddenDim "
        "model.criticHiddenDim model.dropout hardware.gpuName hardware.gpuMemoryGb "
        "hardware.cpuCount hardware.ramGb hardware.system hardware.python hardware.torch "
        "hardware.cuda resume.parentRunId resume.step resume.epoch resume.checkpoint "
        "precision precisionMode gradientAccumulation effectiveBatchSize maxBatchEvents "
        "lengthBucketing lrSchedule warmupSteps subsetMode maxOptimizerSteps timeBudgetSeconds "
        "parallelEnvironments bridgeWorkers gamesPerUpdate valueNormalization valueScale "
        "checkpointEverySteps checkpointEverySeconds validationEveryEpochs validationEverySteps "
        "validationCacheReused"
    ).split()
)


def is_uploaded_metric(name: str) -> bool:
    return name in UPLOADED_METRICS or _UPLOADED_BREAKDOWNS.fullmatch(name) is not None


def is_safe_text(value: str) -> bool:
    """Reject paths, key-like strings and anything long enough to carry a record."""
    if not value or len(value) > 128 or not value.isprintable():
        return False
    if "\\" in value or value.startswith(("/", "~", ".")) or ".." in value:
        return False
    if re.match(r"[A-Za-z]:", value) or "@" in value or "://" in value:
        return False
    if _GENERATION_SEED.search(value):
        return False
    secret = os.environ.get("WANDB_API_KEY")
    return not secret or secret not in value


def uploaded_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """The subset of the metadata that may be uploaded."""
    kept: dict[str, Any] = {}
    for key, value in metadata.items():
        if key not in UPLOADED_METADATA or value is None:
            continue
        if isinstance(value, bool | int):
            kept[key] = value
        elif isinstance(value, float) and math.isfinite(value):
            kept[key] = value
        elif key == "datasetFingerprint":
            # A hash that this module computes itself, although it looks like a seed.
            if isinstance(value, str) and _GENERATION_SEED.fullmatch(value):
                kept[key] = value
        elif isinstance(value, str) and is_safe_text(value):
            kept[key] = value
    return kept


def dataset_fingerprint(path: str | Path | None) -> str | None:
    """Hash the manifest of a view directory, or the bytes of a single file."""
    if not path:
        return None
    target = Path(path)
    if target.is_dir():
        return _directory_fingerprint(target)
    if not target.is_file():
        return None
    with target.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _directory_fingerprint(root: Path) -> str | None:
    """Hash the content checksums of every part, in order, through nested manifests.

    Names, locations and dates are left out, so a copied dataset keeps its fingerprint.
    """
    try:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        digest = hashlib.sha256()
        for part in manifest.get("files") or []:
            digest.update(f"part {part['rows']} {part['contentSha256']}\n".encode())
        if "files" not in manifest:
            for block in manifest.get("blocks") or manifest.get("sources") or []:
                child = _directory_fingerprint(root / (block.get("name") or block["path"]))
                if child is None:
                    return None
                digest.update(f"block {child}\n".encode())
        return digest.hexdigest()
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return None


def _git(*arguments: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *arguments],
            cwd=Path(__file__).resolve().parents[3],
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def environment_metadata(device: torch.device) -> dict[str, Any]:
    status = _git("status", "--porcelain")
    metadata: dict[str, Any] = {
        "gitCommit": _git("rev-parse", "HEAD"),
        "gitDirty": None if status is None else bool(status),
        "hardware.cpuCount": os.cpu_count(),
        "hardware.system": platform.system(),
        "hardware.python": platform.python_version(),
        "hardware.torch": str(torch.__version__),
    }
    if importlib.util.find_spec("psutil") is not None:
        import psutil

        metadata["hardware.ramGb"] = round(psutil.virtual_memory().total / 2**30, 1)
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        metadata["hardware.gpuName"] = properties.name
        metadata["hardware.gpuMemoryGb"] = round(properties.total_memory / 2**30, 1)
        metadata["hardware.cuda"] = torch.version.cuda
    return metadata


def training_metadata(config: dict[str, Any], model_config: dict[str, Any]) -> dict[str, Any]:
    """Flatten a training configuration. Paths and other unlisted fields are left out."""
    metadata = {key: value for key, value in config.items() if key in UPLOADED_METADATA}
    metadata.update({f"model.{key}": value for key, value in model_config.items()})
    # In the reinforcement learning stages this seed also deals the cards, so
    # publishing it would reveal every hidden hand. It stays in config.json.
    if config.get("stage") in {"supervised", "imitation"}:
        metadata["trainingSeed"] = config.get("seed")
    return metadata
