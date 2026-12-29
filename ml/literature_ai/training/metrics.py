from __future__ import annotations

import json
import logging
import math
import secrets
import time
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any

import torch

from literature_ai.training.observability import (
    ObservabilityConfig,
    is_safe_text,
    is_uploaded_metric,
)
from literature_ai.training.profiling import SystemMonitor
from literature_ai.training.tracking import WandbSink, describe_error

LOGGER = logging.getLogger("literature_ai.observability")


def new_run_id(stage: str) -> str:
    # `secrets` leaves the seeded training generators untouched.
    return f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{stage.replace('_', '-')}-{secrets.token_hex(3)}"


class ExperimentLogger:
    """Records one run in its own folder, `<log_dir>/<run_id>`, and optionally in W&B.

    Every row is on disk as soon as it is logged, so an interrupted run keeps
    everything up to that point. Use it as a context manager to close it on any
    outcome.
    """

    def __init__(
        self,
        log_dir: str | Path,
        config: dict[str, Any],
        *,
        observability: ObservabilityConfig | None = None,
        metadata: dict[str, Any] | None = None,
        device: torch.device | None = None,
        parent_run_id: str | None = None,
    ) -> None:
        self.observability = observability or ObservabilityConfig()
        self.root = Path(log_dir)
        stage = str(config.get("stage", "run"))
        continued = self.observability.resume == "continue" and parent_run_id is not None
        self.run_id = parent_run_id if continued and parent_run_id else new_run_id(stage)
        self.log_dir = self.root / self.run_id
        self.metrics_path = self.log_dir / "metrics.jsonl"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.records: list[dict[str, Any]] = []
        self.dropped_metrics: set[str] = set()
        self._seen: set[tuple[Any, ...]] = set()
        self._pending: list[str] = []
        self._closed = False
        self._step = 0
        self._epoch: int | None = None
        # Elapsed time carries on from the last row when a run is continued.
        previous_seconds = self._read_previous() if continued else 0.0
        self.started = time.time() - previous_seconds
        self.metadata = {"runId": self.run_id, **(metadata or {})}
        if not continued or not (self.log_dir / "config.json").exists():
            self._write_json(self.log_dir / "config.json", config)
            self._write_json(self.log_dir / "metadata.json", self.metadata)
        self._write_json(self.root / "latest.json", {"runId": self.run_id})
        self.monitor = SystemMonitor(self.observability.system_every_seconds, device)
        experiment = str(config.get("experimentId", stage))
        self.run_name = self.observability.run_name or (
            f"{experiment}-{self.run_id}" if is_safe_text(experiment) else self.run_id
        )
        self.sink = WandbSink.start(
            self.observability,
            self.run_id,
            self.run_name,
            self.metadata,
            self.log_dir,
            resume=continued,
        )
        if continued:
            self.log({"event": "resumed", "metadata": self.metadata})

    def __enter__(self) -> ExperimentLogger:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        if error is None:
            self.close()
        elif isinstance(error, KeyboardInterrupt | SystemExit):
            self.close(status="interrupted")
        else:
            self.close({"error": describe_error(error)}, status="failed")

    def log(self, payload: dict[str, Any]) -> None:
        """Append one local row. Nothing passed here is uploaded."""
        row = {
            "wall_clock_seconds": time.time() - self.started,
            "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "run_id": self.run_id,
            **payload,
        }
        nonfinite: list[str] = []
        row = _plain(row, "", nonfinite)
        if nonfinite:
            row["nonfinite"] = nonfinite
        self.records.append(row)
        self._pending.append(json.dumps(row, allow_nan=False) + "\n")
        self._flush_rows()

    def emit(
        self,
        event: str,
        metrics: dict[str, Any],
        *,
        step: int,
        epoch: int | None = None,
        record: dict[str, Any] | None = None,
    ) -> bool:
        """Log namespaced metrics locally and, where allowed, to W&B.

        `record` holds extra fields for the local row only. A row that this run
        has already logged for the same event, step and epoch is skipped.
        """
        key = (event, step, epoch, (record or {}).get("kind"))
        if key in self._seen:
            return False
        self._seen.add(key)
        self._step, self._epoch = step, epoch
        self._write(event, metrics, step, epoch, record)
        self.sample_system()
        return True

    def sample_system(self, force: bool = False) -> None:
        sample = self.monitor.sample(force)
        if sample:
            self._write("system", sample, self._step, self._epoch, None)

    def checkpoint(
        self,
        path: str | Path,
        kind: str,
        *,
        step: int,
        epoch: int | None = None,
        validation_loss: float | None = None,
        save_seconds: float | None = None,
    ) -> None:
        """Record a checkpoint that was just saved. The file itself never leaves the disk."""
        file_path = Path(path)
        details = file_path.stat()
        metrics: dict[str, Any] = {
            "checkpoints/size_mb": details.st_size / 2**20,
            "checkpoints/created_unix": details.st_mtime,
            "checkpoints/step": step,
        }
        for name, value in (
            ("epoch", epoch),
            ("validation_loss", validation_loss),
            ("save_seconds", save_seconds),
        ):
            if value is not None:
                metrics[f"checkpoints/{name}"] = value
        record = {"kind": f"{kind}:{file_path.name}", "path": str(file_path)}
        if self.emit("checkpoint", metrics, step=step, epoch=epoch, record=record):
            self._summarize({f"checkpoints/{kind}_file": file_path.name})

    def checkpoint_state(self, global_step: int) -> dict[str, Any]:
        """What a checkpoint stores, so that a resumed run can name its parent."""
        return {"runId": self.run_id, "globalStep": global_step}

    def close(self, summary: dict[str, Any] | None = None, status: str = "finished") -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.sample_system(force=True)
        finally:
            self._summarize({"run_status": status})
            if self.sink is not None:
                clean = status in {"finished", "step_budget", "time_budget", "memory_budget"}
                self.sink.finish(0 if clean else 1)
            payload = {
                "wall_clock_seconds": time.time() - self.started,
                "records": len(self.records),
                "run_id": self.run_id,
                "status": status,
                "wandb_mode": self.sink.mode if self.sink is not None else "disabled",
                "wandb_error": self.sink.error if self.sink is not None else None,
                "not_uploaded": sorted(self.dropped_metrics),
                **(summary or {}),
            }
            self._flush_rows()
            self._write_json(self.log_dir / "summary.json", _plain(payload, "", []))

    def _write(
        self,
        event: str,
        metrics: dict[str, Any],
        step: int,
        epoch: int | None,
        record: dict[str, Any] | None,
    ) -> None:
        # Fields of the older flat format stay at the top level of the row.
        self.log(
            {"event": event, "global_step": step, "epoch": epoch}
            | (record or {})
            | {"metrics": metrics}
        )
        if self.sink is None:
            return
        upload: dict[str, float] = {}
        for name, value in _plain(metrics, "", []).items():
            if not is_uploaded_metric(name):
                self.dropped_metrics.add(name)
            elif isinstance(value, bool | int | float):
                upload[name] = value
        if upload:
            upload["global_step"] = step
            if epoch is not None:
                upload["epoch"] = epoch
            self.sink.log(upload)

    def _summarize(self, values: dict[str, str]) -> None:
        if self.sink is not None:
            self.sink.summarize({key: text for key, text in values.items() if is_safe_text(text)})

    def _read_previous(self) -> float:
        if not self.metrics_path.exists():
            return 0.0
        seconds = 0.0
        for line in self.metrics_path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # The last line of a killed run may be incomplete.
            seconds = max(seconds, float(row.get("wall_clock_seconds") or 0.0))
            if "event" in row and "global_step" in row:
                self._seen.add(
                    (row["event"], row["global_step"], row.get("epoch"), row.get("kind"))
                )
        with self.metrics_path.open("r+b") as handle:
            handle.seek(0, 2)
            if handle.tell():
                handle.seek(-1, 2)
                if handle.read(1) != b"\n":
                    handle.write(b"\n")
        return seconds

    def _flush_rows(self) -> None:
        # Sync clients and virus scanners can lock a file briefly on Windows. The
        # rows then wait for the next write.
        try:
            with self.metrics_path.open("a", encoding="utf-8") as handle:
                handle.write("".join(self._pending))
            self._pending.clear()
        except OSError as error:
            LOGGER.warning(
                "Could not write %d metric rows yet: %s", len(self._pending), describe_error(error)
            )

    @staticmethod
    def _write_json(path: Path, payload: dict[str, Any]) -> None:
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _plain(value: Any, path: str, nonfinite: list[str]) -> Any:
    """Convert to strict JSON. Nonfinite numbers become null and are listed by name."""
    if isinstance(value, dict):
        return {
            str(key): _plain(item, f"{path}.{key}" if path else str(key), nonfinite)
            for key, item in value.items()
        }
    if isinstance(value, list | tuple):
        return [_plain(item, f"{path}[{index}]", nonfinite) for index, item in enumerate(value)]
    if hasattr(value, "item") and getattr(value, "size", None) is not None:
        value = value.item()  # A tensor or NumPy value; more than one element is an error.
    if isinstance(value, float) and not math.isfinite(value):
        nonfinite.append(path)
        return None
    return value
