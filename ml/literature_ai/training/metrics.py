from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class ExperimentLogger:
    def __init__(self, log_dir: str | Path, config: dict[str, Any]) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.started = time.time()
        self.records: list[dict[str, Any]] = []
        (self.log_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    def log(self, payload: dict[str, Any]) -> None:
        record = {"wall_clock_seconds": time.time() - self.started, **payload}
        self.records.append(record)
        with (self.log_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    def close(self, summary: dict[str, Any] | None = None) -> None:
        payload = {
            "wall_clock_seconds": time.time() - self.started,
            "records": len(self.records),
            **(summary or {}),
        }
        (self.log_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
