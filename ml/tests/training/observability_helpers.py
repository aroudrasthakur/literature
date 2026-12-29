from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

from literature_ai.training.config import TrainingConfig
from literature_ai.training.observability import ObservabilityConfig
from tests.training.view_helpers import make_training_view


class FakeRun:
    """Accepts only the calls the sink should make. Any other, such as an upload, fails."""

    def __init__(self, options: dict[str, Any], log_error: Exception | None) -> None:
        self.options = options
        self.log_error = log_error
        self.rows: list[dict[str, Any]] = []
        self.summary: dict[str, Any] = {}
        self.defined: list[tuple[str, dict[str, Any]]] = []
        self.exit_code: int | None = None

    def define_metric(self, name: str, **options: Any) -> None:
        self.defined.append((name, options))

    def log(self, metrics: dict[str, Any]) -> None:
        if self.log_error is not None:
            raise self.log_error
        self.rows.append(dict(metrics))

    def finish(self, exit_code: int) -> None:
        self.exit_code = exit_code


class FakeWandb(types.ModuleType):
    """Stands in for the `wandb` package, so that tests need no network or key."""

    def __init__(self, init_errors: dict[str, Exception] | None = None) -> None:
        super().__init__("wandb")
        self.init_errors = init_errors or {}
        self.log_error: Exception | None = None
        self.runs: list[FakeRun] = []
        self.attempts: list[str] = []
        self.Settings = lambda **options: options

    def init(self, **options: Any) -> FakeRun:
        self.attempts.append(options["mode"])
        if options["mode"] in self.init_errors:
            raise self.init_errors[options["mode"]]
        self.runs.append(FakeRun(options, self.log_error))
        return self.runs[-1]


def write_views(path: Path, train: int = 5, validation: int = 2) -> Path:
    rows = [make_training_view(f"g-train-{index}", f"deal-train-{index}") for index in range(train)]
    rows += [
        make_training_view(f"g-val-{index}", f"deal-val-{index}", split="validation")
        for index in range(validation)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def supervised_config(tmp_path: Path, mode: str = "disabled", **changes: Any) -> TrainingConfig:
    options: dict[str, Any] = {
        "stage": "supervised",
        "dataset_path": str(write_views(tmp_path / "views.jsonl")),
        "supervised_epochs": 2,
        "batch_size": 2,
        "early_stopping_patience": 10,
        "checkpoint_dir": str(tmp_path / "checkpoints"),
        "log_dir": str(tmp_path / "logs"),
        "observability": ObservabilityConfig(wandb_mode=mode, log_every_steps=2),
    }
    return TrainingConfig(**{**options, **changes})


def run_folder(log_dir: str | Path) -> Path:
    root = Path(log_dir)
    latest = json.loads((root / "latest.json").read_text(encoding="utf-8"))
    return root / latest["runId"]


def read_rows(log_dir: str | Path) -> list[dict[str, Any]]:
    text = (run_folder(log_dir) / "metrics.jsonl").read_text(encoding="utf-8")

    def refuse(token: str) -> None:
        raise AssertionError(f"{token} is not valid JSON")

    return [json.loads(line, parse_constant=refuse) for line in text.splitlines()]


def read_summary(log_dir: str | Path) -> dict[str, Any]:
    return json.loads((run_folder(log_dir) / "summary.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    # python -m tests.training.observability_helpers <file> writes synthetic smoke records.
    print(write_views(Path(sys.argv[1]), train=64, validation=16))
