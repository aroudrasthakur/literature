"""What supervised and imitation training share for long runs.

Budgets, update windows, precision, schedules and the timing of checkpoints.
"""

from __future__ import annotations

import math
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn

from literature_ai.contracts.errors import ContractError
from literature_ai.data.encoding import EncodedView
from literature_ai.training.config import TrainingConfig
from literature_ai.training.precision import Precision, learning_rate_factor
from literature_ai.training.production import ProductionConfig

# Tokens that every record carries besides its history.
FIXED_TOKENS = 55


def history_length(record: Any) -> int:
    return record.history_length if isinstance(record, EncodedView) else len(record.history)


def micro_batches(records: list[Any], size: int, settings: ProductionConfig) -> list[list[Any]]:
    """Split the records of one update into passes that fit in memory."""
    if settings.length_bucketing:
        records = sorted(records, key=history_length)
    budget = settings.max_batch_events
    parts: list[list[Any]] = []
    current: list[Any] = []
    longest = 0
    for record in records:
        length = history_length(record)
        width = max(longest, length)
        too_long = budget is not None and (len(current) + 1) * (width + FIXED_TOKENS) > budget
        if current and (len(current) == size or too_long):
            parts.append(current)
            current, width = [], length
        current.append(record)
        longest = width
    if current:
        parts.append(current)
    return parts


def process_memory_mb() -> float | None:
    try:
        import psutil
    except ImportError:
        return None
    process = psutil.Process()
    total = process.memory_info().rss
    for child in process.children(recursive=True):
        try:
            total += child.memory_info().rss
        except psutil.Error:
            continue
    return total / 2**20


class TrainingSession:
    def __init__(
        self,
        config: TrainingConfig,
        device: torch.device,
        optimizer: torch.optim.Optimizer,
        base_rate: float,
        total_steps: int,
        resumed: dict[str, Any] | None = None,
    ) -> None:
        self.config = config
        self.settings = config.production
        self.optimizer = optimizer
        self.base_rate = base_rate
        self.precision = Precision(self.settings.precision, device)
        saved = resumed or {}
        self.precision.restore(saved.get("scaler"))
        # The schedule keeps the length it was planned for, also after a resume.
        self.horizon = int(saved.get("horizon") or total_steps)
        self.skipped = int(saved.get("skipped") or 0)
        self.window = config.batch_size * self.settings.gradient_accumulation
        self.started = time.monotonic()
        self.last_save = self.started
        self.last_saved_step: int | None = None
        self.stop_reason: str | None = None
        self.safe = True
        self._cursor: Callable[[], dict[str, Any]] | None = None
        if config.memory_limit_mb is not None and process_memory_mb() is None:
            print("memoryLimitMb is ignored because psutil is not installed", file=sys.stderr)

    @property
    def custom_update(self) -> bool:
        settings = self.settings
        return (
            settings.accumulates
            or self.precision.dtype is not None
            or settings.lr_schedule != "constant"
            or settings.warmup_steps > 0
        )

    def state(self) -> dict[str, Any]:
        """Only what a resumed run needs beyond the defaults."""
        state: dict[str, Any] = {}
        scaler = self.precision.state()
        if scaler is not None:
            state["scaler"] = scaler
            state["skipped"] = self.skipped
        if self.settings.lr_schedule != "constant":
            state["horizon"] = self.horizon
        return state

    def prepare_update(self, step: int) -> None:
        self.optimizer.zero_grad()
        settings = self.settings
        if settings.lr_schedule != "constant" or settings.warmup_steps:
            factor = learning_rate_factor(
                settings.lr_schedule,
                step,
                settings.warmup_steps,
                self.horizon,
                settings.min_lr_ratio,
            )
            for group in self.optimizer.param_groups:
                group["lr"] = self.base_rate * factor

    def apply_update(self, parameters: Any, loss: float, kind: str) -> float:
        """Clip and apply the accumulated gradients. Returns their norm."""
        if not math.isfinite(loss):
            raise ContractError(f"nonfinite {kind} loss")
        self.precision.unscale(self.optimizer)
        norm = float(nn.utils.clip_grad_norm_(parameters, self.config.grad_clip))
        if not math.isfinite(norm) and self.precision.scaler is None:
            raise ContractError(f"nonfinite {kind} gradient")
        self.safe = False
        if not self.precision.step(self.optimizer):
            self.skipped += 1
        return norm

    def update_metrics(self, records: list[Any], parts: list[list[Any]]) -> dict[str, float]:
        if not self.settings.detailed_metrics:
            return {}
        used = sum(history_length(record) + FIXED_TOKENS for record in records)
        padded = sum(len(part) * (max(map(history_length, part)) + FIXED_TOKENS) for part in parts)
        return {
            "train/effective_batch_size": float(len(records)),
            "train/skipped_updates": float(self.skipped),
            "data/padding_overhead": padded / max(used, 1) - 1.0,
            "data/mean_history_length": (used - FIXED_TOKENS * len(records)) / len(records),
        }

    def progress(self, records: int, minibatch: int, steps: int) -> dict[str, float]:
        if not self.settings.detailed_metrics:
            return {}
        values = {
            "data/epoch_completion": minibatch / max(steps, 1),
            "data/records_consumed": float(min(records, minibatch * self.window)),
        }
        if self.last_saved_step is not None:
            values["checkpoints/last_step"] = float(self.last_saved_step)
            values["checkpoints/age_seconds"] = time.monotonic() - self.last_save
        return values

    def budget(self, step: int) -> str | None:
        settings = self.settings
        if settings.max_optimizer_steps is not None and step >= settings.max_optimizer_steps:
            return "step_budget"
        if settings.time_budget_seconds is not None:
            allowed = settings.time_budget_seconds - settings.stop_margin_seconds
            if time.monotonic() - self.started >= allowed:
                return "time_budget"
        limit = self.config.memory_limit_mb
        if limit is not None and step % 10 == 0:
            used = process_memory_mb()
            if used is not None and used > limit:
                return "memory_budget"
        return None

    def checkpoint_due(self, step: int) -> bool:
        every = self.config.checkpoint_every_steps
        if every is not None and step % every == 0:
            return True
        seconds = self.settings.checkpoint_every_seconds
        return seconds is not None and time.monotonic() - self.last_save >= seconds

    def saved(self, step: int) -> None:
        self.last_save = time.monotonic()
        self.last_saved_step = step

    def validates_epoch(self, epoch: int, epochs: int) -> bool:
        every = self.settings.validation_every_epochs
        return (epoch + 1) % every == 0 or epoch + 1 == epochs

    def validates_step(self, step: int) -> bool:
        every = self.settings.validation_every_steps
        return every is not None and step % every == 0

    def improved(self, value: float, best: float) -> bool:
        return value < best - self.settings.early_stopping_min_delta

    def mark(self, cursor: Callable[[], dict[str, Any]]) -> None:
        """Record that the run is at a point from which it can be resumed."""
        self._cursor = cursor
        self.safe = True

    @contextmanager
    def guarded(self, save: Callable[[dict[str, Any]], None] | None) -> Iterator[None]:
        """Save where the run stands when it is interrupted, if that is asked for."""
        if not self.settings.emergency_checkpoint or save is None:
            yield
            return
        previous = None
        if threading.current_thread() is threading.main_thread():

            def interrupt(_number: int, _frame: Any) -> None:
                raise KeyboardInterrupt

            previous = signal.signal(signal.SIGTERM, interrupt)
        try:
            yield
        except KeyboardInterrupt:
            if self.safe and self._cursor is not None:
                save(self._cursor())
            raise
        finally:
            if previous is not None:
                signal.signal(signal.SIGTERM, previous)
