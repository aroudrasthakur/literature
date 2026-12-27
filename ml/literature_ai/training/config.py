from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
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

TRAINING_SCHEMA_VERSION = 1
SUPPORTED_STAGES = ("supervised", "imitation", "mappo", "self_play")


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
    demonstration_path: str | None = None
    checkpoint_dir: str = "runs/smoke"
    log_dir: str = "runs/smoke/logs"
    cpu_threads: int = 1

    def validate(self) -> None:
        if self.schema_version != TRAINING_SCHEMA_VERSION:
            raise ContractError("unsupported training schema version")
        if self.stage not in SUPPORTED_STAGES:
            raise ContractError(f"unsupported training stage: {self.stage}")
        if self.device not in {"cpu", "cuda"}:
            raise ContractError("device must be cpu or cuda")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ContractError("cuda was requested but is not available")
        if self.optimizer not in {"adam", "adamw"}:
            raise ContractError("optimizer must be adam or adamw")
        if self.joint_encoder_training and self.freeze_belief_encoder:
            raise ContractError("joint encoder training cannot freeze the belief encoder")
        if self.max_decisions < 1 or self.max_updates < 1 or self.max_games < 1:
            raise ContractError("training limits must be positive")
        if self.batch_size < 1 or self.ppo_epochs < 1 or self.supervised_epochs < 1:
            raise ContractError("batch size and epoch counts must be positive")
        if self.cpu_threads < 1:
            raise ContractError("cpu thread limit must be positive")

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
            "demonstrationPath": self.demonstration_path,
            "checkpointDir": self.checkpoint_dir,
            "logDir": self.log_dir,
            "cpuThreads": self.cpu_threads,
            "rulesetId": RULESET_ID,
            "rulesetVersion": RULESET_VERSION,
            "modelSchemaVersion": MODEL_SCHEMA_VERSION,
            "memorySchemaVersion": MEMORY_SCHEMA_VERSION,
            "featureSchemaVersion": FEATURE_SCHEMA_VERSION,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TrainingConfig:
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
            demonstration_path=payload.get("demonstrationPath"),
            checkpoint_dir=str(payload.get("checkpointDir", "runs/smoke")),
            log_dir=str(payload.get("logDir", "runs/smoke/logs")),
            cpu_threads=int(payload.get("cpuThreads", 1)),
        )
        config.validate()
        return config

    @classmethod
    def load(cls, path: str | Path) -> TrainingConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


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
    return make_rng_streams(config.seed)


def resolve_device(config: TrainingConfig) -> torch.device:
    return torch.device(config.device)


def build_optimizer(
    parameters: Any,
    config: TrainingConfig,
) -> torch.optim.Optimizer:
    if config.optimizer == "adam":
        return torch.optim.Adam(
            parameters, lr=config.learning_rate, weight_decay=config.weight_decay
        )
    return torch.optim.AdamW(parameters, lr=config.learning_rate, weight_decay=config.weight_decay)
