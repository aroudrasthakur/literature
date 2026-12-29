"""Step timing and resource sampling that never wait for the GPU between log rows."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from literature_ai.training.metrics import ExperimentLogger

LOGGER = logging.getLogger("literature_ai.observability")
MEGABYTE = 2**20
GIGABYTE = 2**30


class SystemMonitor:
    """Samples at most once per interval, when a row is logged. Zero turns it off."""

    def __init__(self, every_seconds: float, device: torch.device | None = None) -> None:
        self.every_seconds = every_seconds
        self.device = device if device is not None and device.type == "cuda" else None
        self._last = -math.inf
        self._process: Any = None
        self._psutil: Any = None
        self._gpu_probes = {
            "system/gpu_percent": torch.cuda.utilization,
            "system/gpu_temperature_c": torch.cuda.temperature,
        }
        if every_seconds <= 0:
            return
        try:
            import psutil

            self._psutil = psutil
            self._process = psutil.Process()
            # CPU figures are averages since the previous call, so start the count now.
            psutil.cpu_percent()
            self._process.cpu_percent()
        except Exception:
            LOGGER.info("psutil is not available, so CPU and RAM are not recorded.")
            self._psutil = None
        if self.device is not None:
            torch.cuda.reset_peak_memory_stats(self.device)

    def sample(self, force: bool = False) -> dict[str, float]:
        now = time.perf_counter()
        if self.every_seconds <= 0 or (not force and now - self._last < self.every_seconds):
            return {}
        self._last = now
        values: dict[str, float] = {}
        if self._psutil is not None:
            try:
                memory = self._psutil.virtual_memory()
                values["system/cpu_percent"] = self._psutil.cpu_percent()
                values["system/ram_percent"] = memory.percent
                values["system/ram_used_gb"] = memory.used / GIGABYTE
                values["system/process_cpu_percent"] = self._process.cpu_percent()
                values["system/process_ram_gb"] = self._process.memory_info().rss / GIGABYTE
            except Exception:
                self._psutil = None
        if self.device is not None:
            cuda = torch.cuda
            values["system/gpu_allocated_mb"] = cuda.memory_allocated(self.device) / MEGABYTE
            values["system/gpu_reserved_mb"] = cuda.memory_reserved(self.device) / MEGABYTE
            values["system/gpu_peak_allocated_mb"] = (
                cuda.max_memory_allocated(self.device) / MEGABYTE
            )
            values["system/gpu_peak_reserved_mb"] = cuda.max_memory_reserved(self.device) / MEGABYTE
            for name, probe in list(self._gpu_probes.items()):
                try:
                    values[name] = float(probe(self.device))
                except Exception:
                    LOGGER.info("%s is not available on this machine.", name)
                    del self._gpu_probes[name]
        return values


class StepObserver:
    """Averages optimizer steps into one row every `logEverySteps` steps.

    Tensor values are added up on their own device and read only when a row is
    due. Without a logger every method returns at once.
    """

    def __init__(
        self,
        logger: ExperimentLogger | None,
        device: torch.device,
        *,
        start_step: int = 0,
        total_steps: int | None = None,
        automatic: bool = True,
    ) -> None:
        self.logger = logger
        self.step = start_step
        self.total_steps = total_steps
        self.every = logger.observability.log_every_steps if logger and automatic else None
        self._cuda = device.type == "cuda"
        self._reset()

    def _reset(self) -> None:
        self._sums: dict[str, Any] = {}
        self._counts: dict[str, Any] = {}
        self._nonfinite: dict[str, Any] = {}
        self._phases: dict[str, float] = {}
        self._events: list[tuple[str, Any, Any]] = []
        self._steps = 0
        self._samples = 0
        self._started = time.perf_counter()

    def restart_clock(self) -> None:
        """Leave out time spent elsewhere, such as in validation."""
        if self._steps == 0:
            self._started = time.perf_counter()

    @contextmanager
    def phase(self, name: str, on_device: bool = False) -> Iterator[None]:
        if self.logger is None:
            yield
            return
        if on_device and self._cuda:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            yield
            end.record()
            self._events.append((name, start, end))
            return
        started = time.perf_counter()
        yield
        self._phases[name] = self._phases.get(name, 0.0) + time.perf_counter() - started

    def end_step(
        self,
        metrics: dict[str, float | torch.Tensor],
        *,
        samples: int,
        epoch: int | None = None,
    ) -> None:
        self.step += 1
        if self.logger is None:
            return
        for name, value in metrics.items():
            if torch.is_tensor(value):
                value = value.detach()
                finite = torch.isfinite(value)
                nonfinite = ~finite
                kept = torch.where(finite, value, torch.zeros_like(value))
            else:
                finite = math.isfinite(value)
                nonfinite = not finite
                kept = value if finite else 0.0
            self._sums[name] = self._sums.get(name, 0.0) + kept
            self._counts[name] = self._counts.get(name, 0) + finite
            self._nonfinite[name] = self._nonfinite.get(name, 0) + nonfinite
        self._steps += 1
        self._samples += samples
        if self.every is not None and self._steps >= self.every:
            self.flush(epoch)

    def collect(self) -> dict[str, float]:
        """Return the averages since the last call and start again."""
        if self.logger is None or self._steps == 0:
            return {}
        if self._events:
            self._events[-1][2].synchronize()
            for name, start, end in self._events:
                self._phases[name] = self._phases.get(name, 0.0) + start.elapsed_time(end) / 1000.0
        values: dict[str, float] = {}
        for name, total in self._sums.items():
            count = float(self._counts[name])
            # With no finite value there is no average. NaN is stored as null locally.
            values[name] = float(total) / count if count else math.nan
        for name, counter in (
            ("train/loss", "train/nonfinite_losses"),
            ("mappo/total_loss", "train/nonfinite_losses"),
            ("train/grad_norm", "train/nonfinite_gradients"),
            ("mappo/actor_grad_norm", "train/nonfinite_gradients"),
        ):
            if name in self._nonfinite:
                values[counter] = float(self._nonfinite[name])
        elapsed = max(time.perf_counter() - self._started, 1e-9)
        values["performance/samples_per_second"] = self._samples / elapsed
        values["performance/steps_per_second"] = self._steps / elapsed
        values["performance/step_seconds"] = elapsed / self._steps
        for name, seconds in self._phases.items():
            values[f"performance/{name}_seconds"] = seconds / self._steps
        if self.total_steps is not None:
            values["performance/eta_seconds"] = (
                max(self.total_steps - self.step, 0) * elapsed / self._steps
            )
        self._reset()
        return values

    def flush(self, epoch: int | None = None) -> None:
        values = self.collect()
        if values and self.logger is not None:
            values["performance/elapsed_seconds"] = time.time() - self.logger.started
            self.logger.emit("train", values, step=self.step, epoch=epoch)
            self._started = time.perf_counter()
