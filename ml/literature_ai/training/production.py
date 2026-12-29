"""Optional settings for long training runs on large datasets."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, fields
from typing import Any

from literature_ai.contracts.errors import ContractError

CHOICES = {
    "precision": ("fp32", "auto", "fp16", "bf16"),
    "lr_schedule": ("constant", "cosine", "linear"),
    "subset_mode": ("random", "games"),
    "selection_metric": ("nll", "accuracy"),
    "remote_backup_backend": ("none", "filesystem", "kaggle"),
}
# Settings that decide what an update is, so a resumed run must keep them.
FIXED_ON_RESUME = (
    "gradientAccumulation",
    "maxBatchEvents",
    "lengthBucketing",
    "lrSchedule",
    "warmupSteps",
    "minLrRatio",
    "subsetMode",
    "selectionMetric",
    "earlyStoppingMinDelta",
    "validateImitation",
    "validationEveryEpochs",
    "validationEverySteps",
)


def _camel(name: str) -> str:
    head, *rest = name.split("_")
    return head + "".join(part.capitalize() for part in rest)


@dataclass(frozen=True)
class ProductionConfig:
    validation_cache_dir: str | None = None
    subset_mode: str = "random"
    precision: str = "fp32"
    gradient_accumulation: int = 1
    max_batch_events: int | None = None
    length_bucketing: bool = False
    lr_schedule: str = "constant"
    warmup_steps: int = 0
    min_lr_ratio: float = 0.1
    max_optimizer_steps: int | None = None
    time_budget_seconds: float | None = None
    stop_margin_seconds: float = 0.0
    checkpoint_every_seconds: float | None = None
    recovery_checkpoints: int = 0
    emergency_checkpoint: bool = False
    remote_backup_backend: str = "none"
    remote_backup_target: str | None = None
    remote_backup_every_seconds: float = 3600.0
    validate_imitation: bool = False
    validation_every_epochs: int = 1
    validation_every_steps: int | None = None
    validation_batch_size: int | None = None
    selection_metric: str = "nll"
    early_stopping_min_delta: float = 0.0
    detailed_metrics: bool = False

    @property
    def accumulates(self) -> bool:
        return (
            self.gradient_accumulation > 1
            or self.max_batch_events is not None
            or self.length_bucketing
        )

    def validate(self) -> None:
        for name, choices in CHOICES.items():
            if getattr(self, name) not in choices:
                raise ContractError(f"{_camel(name)} must be one of {', '.join(choices)}")
        for name in ("gradient_accumulation", "validation_every_epochs"):
            if getattr(self, name) < 1:
                raise ContractError(f"{_camel(name)} must be positive")
        for name in (
            "max_batch_events",
            "max_optimizer_steps",
            "time_budget_seconds",
            "checkpoint_every_seconds",
            "validation_every_steps",
            "validation_batch_size",
        ):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ContractError(f"{_camel(name)} must be positive when configured")
        for name in (
            "warmup_steps",
            "stop_margin_seconds",
            "recovery_checkpoints",
            "remote_backup_every_seconds",
            "early_stopping_min_delta",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ContractError(f"{_camel(name)} cannot be negative")
        if not 0.0 <= self.min_lr_ratio <= 1.0:
            raise ContractError("minLrRatio must be between 0 and 1")
        if self.time_budget_seconds is not None and (
            self.stop_margin_seconds >= self.time_budget_seconds
        ):
            raise ContractError("stopMarginSeconds must be shorter than timeBudgetSeconds")
        if self.remote_backup_backend != "none" and not self.remote_backup_target:
            raise ContractError("remote backups need remoteBackupTarget")
        if self.remote_backup_backend == "kaggle" and not re.fullmatch(
            r"[\w-]+/[\w-]+", str(self.remote_backup_target)
        ):
            raise ContractError("a Kaggle backup target must look like owner/dataset")

    def to_dict(self) -> dict[str, Any]:
        return {_camel(item.name): getattr(self, item.name) for item in fields(self)}

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> ProductionConfig:
        if payload is None:
            return cls()
        if not isinstance(payload, dict):
            raise ContractError("production must be an object")
        known = {_camel(item.name): item for item in fields(cls)}
        unknown = sorted(set(payload) - set(known))
        if unknown:
            raise ContractError(f"unknown production configuration fields: {unknown}")
        values: dict[str, Any] = {}
        for key, value in payload.items():
            item = known[key]
            kind = str(item.type)
            if value is None:
                if "None" not in kind:
                    raise ContractError(f"{key} cannot be null")
                values[item.name] = None
                continue
            if kind.startswith("bool"):
                if not isinstance(value, bool):
                    raise ContractError(f"{key} must be true or false")
                values[item.name] = value
            elif kind.startswith("str"):
                if not isinstance(value, str) or not value:
                    raise ContractError(f"{key} must be a nonempty string")
                values[item.name] = value
            else:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ContractError(f"{key} must be a number")
                if kind.startswith("int"):
                    if value != int(value):
                        raise ContractError(f"{key} must be a whole number")
                    values[item.name] = int(value)
                else:
                    values[item.name] = float(value)
        config = cls(**values)
        config.validate()
        return config
