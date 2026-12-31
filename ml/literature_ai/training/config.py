from __future__ import annotations

import json
import math
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.seats import SEAT_IDS
from literature_ai.contracts.version import (
    FEATURE_SCHEMA_VERSION,
    MEMORY_SCHEMA_VERSION,
    MODEL_SCHEMA_VERSION,
    RULESET_ID,
    RULESET_VERSION,
)
from literature_ai.training.observability import ObservabilityConfig, reject_generation_seed
from literature_ai.training.production import ProductionConfig
from literature_ai.training.value_normalization import VALUE_NORMALIZATIONS

TRAINING_SCHEMA_VERSION = 1
SUPPORTED_STAGES = (
    "supervised",
    "imitation",
    "mappo",
    "self_play",
    "joint_finetuning",
)
INITIALIZATION_MODES = ("from_scratch", "stage_init", "resume")
STAGE_PREDECESSORS = {
    "supervised": None,
    "imitation": "supervised",
    "mappo": "imitation",
    "self_play": "mappo",
    "joint_finetuning": "self_play",
}
RESERVED_CONFIG_FIELDS = {
    "rulesetId": "Recorded ruleset identifier; runtime uses the engine contract.",
    "rulesetVersion": "Recorded ruleset version; runtime uses the engine contract.",
    "modelSchemaVersion": "Recorded model schema version.",
    "memorySchemaVersion": "Recorded memory schema version.",
    "featureSchemaVersion": "Recorded feature schema version.",
    "note": "Human-readable documentation that does not affect runtime.",
}
ALLOWED_CONFIG_FIELDS = {
    "schemaVersion",
    "experimentId",
    "stage",
    "device",
    "seed",
    "deterministic",
    "maxDecisions",
    "maxUpdates",
    "maxGames",
    "maxTransitionsPerGame",
    "wallClockSeconds",
    "batchSize",
    "learningRate",
    "actorLearningRate",
    "criticLearningRate",
    "encoderLearningRate",
    "weightDecay",
    "optimizer",
    "gradClip",
    "supervisedEpochs",
    "earlyStoppingPatience",
    "gamma",
    "gaeLambda",
    "ppoClip",
    "entropyCoef",
    "valueCoef",
    "ppoEpochs",
    "auxBeliefCoef",
    "freezeBeliefEncoder",
    "jointEncoderTraining",
    "rewardConfig",
    "curriculumConfig",
    "datasetPath",
    "validationDatasetPath",
    "demonstrationPath",
    "validationDemonstrationPath",
    "splitManifestPath",
    "validationFraction",
    "checkpointDir",
    "logDir",
    "cpuThreads",
    "initCheckpoint",
    "resumeCheckpoint",
    "initializationMode",
    "allowRandomInit",
    "allowOverwrite",
    "maxRetainedCheckpoints",
    "checkpointFrequency",
    "difficulty",
    "difficultyBySeat",
    "difficultyDistribution",
    "evaluationConfig",
    "opponentPopulation",
    "memoryLimitMb",
    "modelConfigPath",
    "policyCacheCapacity",
    "observability",
    "maxTrainRecords",
    "maxValidationRecords",
    "shuffleBuffer",
    "dataWorkers",
    "prefetchChunks",
    "pinMemory",
    "checkpointEverySteps",
    "parallelEnvironments",
    "bridgeWorkers",
    "gamesPerUpdate",
    "valueNormalization",
    "valueScale",
    "production",
    *RESERVED_CONFIG_FIELDS,
}


@dataclass(frozen=True)
class TrainingConfig:
    schema_version: int = TRAINING_SCHEMA_VERSION
    experiment_id: str = "smoke"
    stage: str = "supervised"
    device: str = "cpu"
    seed: int = 7
    deterministic: bool = True
    max_decisions: int = 8
    max_updates: int = 1
    max_games: int = 1
    max_transitions_per_game: int = 16
    wall_clock_seconds: int = 120
    batch_size: int = 4
    learning_rate: float = 3e-4
    actor_learning_rate: float | None = None
    critic_learning_rate: float | None = None
    encoder_learning_rate: float | None = None
    weight_decay: float = 0.0
    optimizer: str = "adamw"
    grad_clip: float = 0.5
    supervised_epochs: int = 3
    early_stopping_patience: int = 2
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ppo_clip: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    ppo_epochs: int = 4
    aux_belief_coef: float = 0.0
    freeze_belief_encoder: bool = True
    joint_encoder_training: bool = False
    reward_config: str = "r1"
    curriculum_config: str = "smoke"
    dataset_path: str | None = None
    validation_dataset_path: str | None = None
    demonstration_path: str | None = None
    validation_demonstration_path: str | None = None
    split_manifest_path: str | None = None
    validation_fraction: float = 0.5
    checkpoint_dir: str = "runs/smoke"
    log_dir: str = "runs/smoke/logs"
    cpu_threads: int = 1
    init_checkpoint: str | None = None
    resume_checkpoint: str | None = None
    initialization_mode: str = "from_scratch"
    allow_random_init: bool = True
    allow_overwrite: bool = True
    max_retained_checkpoints: int = 4
    checkpoint_frequency: int = 1
    difficulty: int = 100
    difficulty_by_seat: dict[str, int] = field(default_factory=dict)
    difficulty_distribution: dict[str, float] = field(default_factory=dict)
    evaluation_config: str = "smoke"
    opponent_population: str | None = None
    memory_limit_mb: int | None = None
    model_config_path: str | None = None
    policy_cache_capacity: int = 4
    max_train_records: int | None = None
    max_validation_records: int | None = None
    shuffle_buffer: int = 8192
    data_workers: int = 0
    prefetch_chunks: int = 4
    pin_memory: bool = True
    checkpoint_every_steps: int | None = None
    # Games that are played side by side, and the engine processes that hold them.
    parallel_environments: int = 1
    bridge_workers: int = 1
    # Whole games that one PPO update learns from.
    games_per_update: int = 1
    value_normalization: str = "none"
    value_scale: float = 100.0
    production: ProductionConfig = field(default_factory=ProductionConfig)
    observability: ObservabilityConfig = field(default_factory=ObservabilityConfig)

    def actor_lr(self) -> float:
        return self.learning_rate if self.actor_learning_rate is None else self.actor_learning_rate

    def critic_lr(self) -> float:
        if self.critic_learning_rate is None:
            return self.learning_rate
        return self.critic_learning_rate

    def encoder_lr(self) -> float:
        if self.encoder_learning_rate is not None:
            return self.encoder_learning_rate
        return self.learning_rate

    def seat_difficulty(self, seat_id: str) -> int:
        if seat_id in self.difficulty_by_seat:
            return int(self.difficulty_by_seat[seat_id])
        return self.difficulty

    def validate(self) -> None:
        if self.schema_version != TRAINING_SCHEMA_VERSION:
            raise ContractError("unsupported training schema version")
        if self.stage not in SUPPORTED_STAGES:
            raise ContractError(f"unsupported training stage: {self.stage}")
        if self.initialization_mode not in INITIALIZATION_MODES:
            raise ContractError(f"unsupported initialization mode: {self.initialization_mode}")
        if self.device not in {"cpu", "cuda"}:
            raise ContractError("device must be cpu or cuda")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ContractError("cuda was requested but is not available")
        if self.optimizer not in {"adam", "adamw"}:
            raise ContractError("optimizer must be adam or adamw")
        if self.joint_encoder_training and self.freeze_belief_encoder:
            raise ContractError("joint encoder training cannot freeze the belief encoder")
        if self.stage == "joint_finetuning" and self.freeze_belief_encoder:
            raise ContractError("joint fine-tuning requires an unfrozen belief encoder")
        if self.max_decisions < 1 or self.max_updates < 1 or self.max_games < 1:
            raise ContractError("training limits must be positive")
        if self.max_transitions_per_game < 1 or self.wall_clock_seconds < 1:
            raise ContractError("runtime limits must be positive")
        if self.batch_size < 1 or self.ppo_epochs < 1 or self.supervised_epochs < 1:
            raise ContractError("batch size and epoch counts must be positive")
        if self.early_stopping_patience < 1:
            raise ContractError("early stopping patience must be positive")
        if self.cpu_threads < 1:
            raise ContractError("cpu thread limit must be positive")
        if self.max_retained_checkpoints < 1 or self.checkpoint_frequency < 1:
            raise ContractError("checkpoint limits must be positive")
        for name, limit in (
            ("maxTrainRecords", self.max_train_records),
            ("maxValidationRecords", self.max_validation_records),
            ("checkpointEverySteps", self.checkpoint_every_steps),
        ):
            if limit is not None and limit < 1:
                raise ContractError(f"{name} must be positive when configured")
        if self.shuffle_buffer < 0 or self.data_workers < 0 or self.prefetch_chunks < 1:
            raise ContractError("shuffleBuffer, dataWorkers or prefetchChunks is out of range")
        for name, value in (
            ("learningRate", self.learning_rate),
            ("actorLearningRate", self.actor_lr()),
            ("criticLearningRate", self.critic_lr()),
            ("encoderLearningRate", self.encoder_lr()),
        ):
            if value <= 0.0:
                raise ContractError(f"{name} must be positive")
        if self.weight_decay < 0.0:
            raise ContractError("weight decay cannot be negative")
        if self.grad_clip <= 0.0:
            raise ContractError("gradient clip must be positive")
        if self.gamma < 0.0 or self.gamma > 1.0:
            raise ContractError("discount factor must be between 0 and 1")
        if self.gae_lambda < 0.0 or self.gae_lambda > 1.0:
            raise ContractError("GAE lambda must be between 0 and 1")
        if self.ppo_clip <= 0.0 or self.ppo_clip >= 1.0:
            raise ContractError("PPO clip must be between 0 and 1")
        if self.entropy_coef < 0.0 or self.value_coef < 0.0 or self.aux_belief_coef < 0.0:
            raise ContractError("loss coefficients cannot be negative")
        if self.validation_fraction <= 0.0 or self.validation_fraction >= 1.0:
            raise ContractError("validation fraction must be between 0 and 1")
        if self.difficulty < 0 or self.difficulty > 100:
            raise ContractError("difficulty must be between 0 and 100")
        for seat, rating in self.difficulty_by_seat.items():
            if seat not in SEAT_IDS:
                raise ContractError(f"unknown seat in difficulty map: {seat}")
            if rating < 0 or rating > 100:
                raise ContractError("per-seat difficulty must be between 0 and 100")
        if min(self.parallel_environments, self.bridge_workers, self.games_per_update) < 1:
            raise ContractError(
                "parallelEnvironments, bridgeWorkers and gamesPerUpdate must be positive"
            )
        if self.bridge_workers > self.parallel_environments:
            raise ContractError("bridgeWorkers cannot exceed parallelEnvironments")
        if self.parallel_environments > self.games_per_update:
            raise ContractError(
                "parallelEnvironments cannot exceed gamesPerUpdate, or some would stay empty"
            )
        if self.value_normalization not in VALUE_NORMALIZATIONS or self.value_scale <= 0.0:
            raise ContractError(
                f"valueNormalization must be one of {VALUE_NORMALIZATIONS} with a positive scale"
            )
        if self.policy_cache_capacity < 1:
            raise ContractError("policy cache capacity must be positive")
        if self.difficulty_distribution:
            total = 0.0
            for key, weight in self.difficulty_distribution.items():
                try:
                    rating = int(key)
                except (TypeError, ValueError) as error:
                    raise ContractError(
                        "difficulty distribution keys must be integer ratings"
                    ) from error
                if str(rating) != str(key) and str(key) != f"{rating}.0":
                    raise ContractError("difficulty distribution keys must be integer ratings")
                if rating < 0 or rating > 100:
                    raise ContractError("difficulty distribution keys must be ratings 0-100")
                if not isinstance(weight, (int, float)) or not math.isfinite(float(weight)):
                    raise ContractError("difficulty distribution weights must be finite")
                if weight < 0.0:
                    raise ContractError("difficulty distribution weights cannot be negative")
                total += weight
            if abs(total - 1.0) > 1e-6:
                raise ContractError("difficulty distribution weights must sum to 1")
        self.production.validate()
        self.observability.validate()
        reject_generation_seed("experimentId", self.experiment_id)
        if self.memory_limit_mb is not None and self.memory_limit_mb < 1:
            raise ContractError("memory limit must be positive when configured")
        if self.initialization_mode == "resume" and not self.resume_checkpoint:
            raise ContractError("resume mode requires resumeCheckpoint")
        if self.initialization_mode == "stage_init" and not self.init_checkpoint:
            raise ContractError("stage initialization requires initCheckpoint")
        predecessor = STAGE_PREDECESSORS[self.stage]
        if (
            predecessor is not None
            and self.initialization_mode == "from_scratch"
            and not self.allow_random_init
        ):
            raise ContractError(
                f"{self.stage} requires a {predecessor} checkpoint unless random init is explicit"
            )
        if self.stage == "supervised" and self.initialization_mode == "stage_init":
            raise ContractError("supervised training has no preceding stage checkpoint")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schemaVersion": self.schema_version,
            "experimentId": self.experiment_id,
            "stage": self.stage,
            "device": self.device,
            "seed": self.seed,
            "deterministic": self.deterministic,
            "maxDecisions": self.max_decisions,
            "maxUpdates": self.max_updates,
            "maxGames": self.max_games,
            "maxTransitionsPerGame": self.max_transitions_per_game,
            "wallClockSeconds": self.wall_clock_seconds,
            "batchSize": self.batch_size,
            "learningRate": self.learning_rate,
            "actorLearningRate": self.actor_learning_rate,
            "criticLearningRate": self.critic_learning_rate,
            "encoderLearningRate": self.encoder_learning_rate,
            "weightDecay": self.weight_decay,
            "optimizer": self.optimizer,
            "gradClip": self.grad_clip,
            "supervisedEpochs": self.supervised_epochs,
            "earlyStoppingPatience": self.early_stopping_patience,
            "gamma": self.gamma,
            "gaeLambda": self.gae_lambda,
            "ppoClip": self.ppo_clip,
            "entropyCoef": self.entropy_coef,
            "valueCoef": self.value_coef,
            "ppoEpochs": self.ppo_epochs,
            "auxBeliefCoef": self.aux_belief_coef,
            "freezeBeliefEncoder": self.freeze_belief_encoder,
            "jointEncoderTraining": self.joint_encoder_training,
            "rewardConfig": self.reward_config,
            "curriculumConfig": self.curriculum_config,
            "datasetPath": self.dataset_path,
            "validationDatasetPath": self.validation_dataset_path,
            "demonstrationPath": self.demonstration_path,
            "validationDemonstrationPath": self.validation_demonstration_path,
            "splitManifestPath": self.split_manifest_path,
            "validationFraction": self.validation_fraction,
            "checkpointDir": self.checkpoint_dir,
            "logDir": self.log_dir,
            "cpuThreads": self.cpu_threads,
            "initCheckpoint": self.init_checkpoint,
            "resumeCheckpoint": self.resume_checkpoint,
            "initializationMode": self.initialization_mode,
            "allowRandomInit": self.allow_random_init,
            "allowOverwrite": self.allow_overwrite,
            "maxRetainedCheckpoints": self.max_retained_checkpoints,
            "checkpointFrequency": self.checkpoint_frequency,
            "difficulty": self.difficulty,
            "difficultyBySeat": dict(self.difficulty_by_seat),
            "difficultyDistribution": dict(self.difficulty_distribution),
            "evaluationConfig": self.evaluation_config,
            "opponentPopulation": self.opponent_population,
            "memoryLimitMb": self.memory_limit_mb,
            "modelConfigPath": self.model_config_path,
            "policyCacheCapacity": self.policy_cache_capacity,
            "maxTrainRecords": self.max_train_records,
            "maxValidationRecords": self.max_validation_records,
            "shuffleBuffer": self.shuffle_buffer,
            "dataWorkers": self.data_workers,
            "prefetchChunks": self.prefetch_chunks,
            "pinMemory": self.pin_memory,
            "checkpointEverySteps": self.checkpoint_every_steps,
            "parallelEnvironments": self.parallel_environments,
            "bridgeWorkers": self.bridge_workers,
            "gamesPerUpdate": self.games_per_update,
            "valueNormalization": self.value_normalization,
            "valueScale": self.value_scale,
            "production": self.production.to_dict(),
            "observability": self.observability.to_dict(),
            "rulesetId": RULESET_ID,
            "rulesetVersion": RULESET_VERSION,
            "modelSchemaVersion": MODEL_SCHEMA_VERSION,
            "memorySchemaVersion": MEMORY_SCHEMA_VERSION,
            "featureSchemaVersion": FEATURE_SCHEMA_VERSION,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TrainingConfig:
        unknown = sorted(set(payload) - ALLOWED_CONFIG_FIELDS)
        if unknown:
            raise ContractError(f"unknown training configuration fields: {unknown}")
        difficulty_by_seat = {
            str(seat): int(rating)
            for seat, rating in dict(payload.get("difficultyBySeat") or {}).items()
        }
        difficulty_distribution = {
            str(key): float(weight)
            for key, weight in dict(payload.get("difficultyDistribution") or {}).items()
        }
        config = cls(
            schema_version=int(payload.get("schemaVersion", TRAINING_SCHEMA_VERSION)),
            experiment_id=str(payload.get("experimentId", "smoke")),
            stage=str(payload.get("stage", "supervised")),
            device=str(payload.get("device", "cpu")),
            seed=int(payload.get("seed", 7)),
            deterministic=bool(payload.get("deterministic", True)),
            max_decisions=int(payload.get("maxDecisions", 8)),
            max_updates=int(payload.get("maxUpdates", 1)),
            max_games=int(payload.get("maxGames", 1)),
            max_transitions_per_game=int(payload.get("maxTransitionsPerGame", 16)),
            wall_clock_seconds=int(payload.get("wallClockSeconds", 120)),
            batch_size=int(payload.get("batchSize", 4)),
            learning_rate=float(payload.get("learningRate", 3e-4)),
            actor_learning_rate=_optional_float(payload.get("actorLearningRate")),
            critic_learning_rate=_optional_float(payload.get("criticLearningRate")),
            encoder_learning_rate=_optional_float(payload.get("encoderLearningRate")),
            weight_decay=float(payload.get("weightDecay", 0.0)),
            optimizer=str(payload.get("optimizer", "adamw")),
            grad_clip=float(payload.get("gradClip", 0.5)),
            supervised_epochs=int(payload.get("supervisedEpochs", 3)),
            early_stopping_patience=int(payload.get("earlyStoppingPatience", 2)),
            gamma=float(payload.get("gamma", 0.99)),
            gae_lambda=float(payload.get("gaeLambda", 0.95)),
            ppo_clip=float(payload.get("ppoClip", 0.2)),
            entropy_coef=float(payload.get("entropyCoef", 0.01)),
            value_coef=float(payload.get("valueCoef", 0.5)),
            ppo_epochs=int(payload.get("ppoEpochs", 4)),
            aux_belief_coef=float(payload.get("auxBeliefCoef", 0.0)),
            freeze_belief_encoder=bool(payload.get("freezeBeliefEncoder", True)),
            joint_encoder_training=bool(payload.get("jointEncoderTraining", False)),
            reward_config=str(payload.get("rewardConfig", "r1")),
            curriculum_config=str(payload.get("curriculumConfig", "smoke")),
            dataset_path=payload.get("datasetPath"),
            validation_dataset_path=payload.get("validationDatasetPath"),
            demonstration_path=payload.get("demonstrationPath"),
            validation_demonstration_path=payload.get("validationDemonstrationPath"),
            split_manifest_path=payload.get("splitManifestPath"),
            validation_fraction=float(payload.get("validationFraction", 0.5)),
            checkpoint_dir=str(payload.get("checkpointDir", "runs/smoke")),
            log_dir=str(payload.get("logDir", "runs/smoke/logs")),
            cpu_threads=int(payload.get("cpuThreads", 1)),
            init_checkpoint=payload.get("initCheckpoint"),
            resume_checkpoint=payload.get("resumeCheckpoint"),
            initialization_mode=str(payload.get("initializationMode", "from_scratch")),
            allow_random_init=bool(payload.get("allowRandomInit", True)),
            allow_overwrite=bool(payload.get("allowOverwrite", True)),
            max_retained_checkpoints=int(payload.get("maxRetainedCheckpoints", 4)),
            checkpoint_frequency=int(payload.get("checkpointFrequency", 1)),
            difficulty=int(payload.get("difficulty", 100)),
            difficulty_by_seat=difficulty_by_seat,
            difficulty_distribution=difficulty_distribution,
            evaluation_config=str(payload.get("evaluationConfig", "smoke")),
            opponent_population=payload.get("opponentPopulation"),
            memory_limit_mb=_optional_int(payload.get("memoryLimitMb")),
            model_config_path=payload.get("modelConfigPath"),
            policy_cache_capacity=int(payload.get("policyCacheCapacity", 4)),
            max_train_records=_optional_int(payload.get("maxTrainRecords")),
            max_validation_records=_optional_int(payload.get("maxValidationRecords")),
            shuffle_buffer=int(payload.get("shuffleBuffer", 8192)),
            data_workers=int(payload.get("dataWorkers", 0)),
            prefetch_chunks=int(payload.get("prefetchChunks", 4)),
            pin_memory=bool(payload.get("pinMemory", True)),
            checkpoint_every_steps=_optional_int(payload.get("checkpointEverySteps")),
            parallel_environments=int(payload.get("parallelEnvironments", 1)),
            bridge_workers=int(payload.get("bridgeWorkers", 1)),
            games_per_update=int(payload.get("gamesPerUpdate", 1)),
            value_normalization=str(payload.get("valueNormalization", "none")),
            value_scale=float(payload.get("valueScale", 100.0)),
            production=ProductionConfig.from_dict(payload.get("production")),
            observability=ObservabilityConfig.from_dict(payload.get("observability")),
        )
        config.validate()
        return config

    @classmethod
    def load(cls, path: str | Path) -> TrainingConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


@dataclass
class RngStreams:
    python: random.Random
    numpy: np.random.Generator
    torch: torch.Generator

    def state(self) -> dict[str, Any]:
        return {
            "python": self.python.getstate(),
            "numpy": self.numpy.bit_generator.state,
            "torch": self.torch.get_state(),
        }

    def restore(self, payload: dict[str, Any]) -> None:
        self.python.setstate(payload["python"])
        self.numpy.bit_generator.state = payload["numpy"]
        self.torch.set_state(payload["torch"])


def make_rng_streams(seed: int) -> RngStreams:
    return RngStreams(
        python=random.Random(seed),
        numpy=np.random.default_rng(seed),
        torch=torch.Generator(device="cpu").manual_seed(seed),
    )


def seat_rng_streams(seed: int) -> dict[str, RngStreams]:
    return {seat: make_rng_streams(seed + 1000 * index) for index, seat in enumerate(SEAT_IDS)}


def configure_runtime(config: TrainingConfig) -> RngStreams:
    config.validate()
    torch.set_num_threads(config.cpu_threads)
    if config.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    return make_rng_streams(config.seed)


def resolve_device(config: TrainingConfig) -> torch.device:
    return torch.device(config.device)


def build_optimizer(
    parameters: Any,
    config: TrainingConfig,
    learning_rate: float | None = None,
) -> torch.optim.Optimizer:
    lr = config.learning_rate if learning_rate is None else learning_rate
    if config.optimizer == "adam":
        return torch.optim.Adam(parameters, lr=lr, weight_decay=config.weight_decay)
    return torch.optim.AdamW(parameters, lr=lr, weight_decay=config.weight_decay)


def capture_rng_state(seat_streams: dict[str, RngStreams] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        payload["cuda"] = torch.cuda.get_rng_state_all()
    if seat_streams is not None:
        payload["seats"] = {seat: stream.state() for seat, stream in seat_streams.items()}
    return payload


def restore_rng_state(payload: dict[str, Any]) -> None:
    if "python" in payload:
        random.setstate(payload["python"])
    if "numpy" in payload:
        np.random.set_state(payload["numpy"])
    if "torch" in payload:
        torch.set_rng_state(payload["torch"])
    if "cuda" in payload and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(payload["cuda"])
