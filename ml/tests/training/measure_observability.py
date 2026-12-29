"""Measure what logging costs per training step, on synthetic records.

    python -m tests.training.measure_observability [--device cuda] [--steps 60]

Rounds alternate between the settings, so that a slow moment on the machine does
not count against one of them. Timing covers the training loop only; starting
and closing a W&B run is reported separately.
"""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path

import torch
from literature_ai.data.dataset import InMemorySupervisedDataset
from literature_ai.data.training_view import parse_training_view
from literature_ai.models.config import ModelConfig
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training import supervised
from literature_ai.training.config import TrainingConfig, configure_runtime
from literature_ai.training.metrics import ExperimentLogger
from literature_ai.training.observability import ObservabilityConfig
from literature_ai.training.profiling import StepObserver
from literature_ai.training.self_play import build_seat_agents
from tests.training.view_helpers import make_training_view

SETTINGS = ("none", "disabled", "offline")


def make_dataset(records: int, history: int, name: str) -> InMemorySupervisedDataset:
    views = []
    for index in range(records):
        view = make_training_view(f"{name}-{index}", include_private=False)
        entry = view["input"]["history"][0]
        view["input"]["history"] = [
            {**entry, "eventsAgo": history - place} for place in range(history)
        ]
        views.append(parse_training_view(view))
    return InMemorySupervisedDataset(views)


def logging_cost(device: str, mode: str, steps: int = 2000) -> float:
    """Milliseconds per step spent in the logging calls themselves, around no work."""
    target = torch.device(device)
    norm = torch.ones((), device=target)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        logger = ExperimentLogger(
            Path(folder),
            {"stage": "supervised"},
            observability=ObservabilityConfig(wandb_mode=mode),
            device=target,
        )
        if mode != "disabled" and logger.sink is None:
            raise RuntimeError(f"W&B did not start in {mode} mode")
        observer = StepObserver(logger, target)
        started = time.perf_counter()
        for _ in range(steps):
            with observer.phase("data"):
                pass
            with observer.phase("loss"):
                pass
            for name in ("forward", "backward", "optimizer"):
                with observer.phase(name, on_device=True):
                    pass
            observer.end_step({"train/loss": 1.0, "train/grad_norm": norm}, samples=1)
        elapsed = time.perf_counter() - started
        logger.close()
    return round(1000 * elapsed / steps, 4)


def measure(device: str, steps: int, rounds: int, batch: int, history: int) -> dict[str, object]:
    config = TrainingConfig(device=device, batch_size=batch, supervised_epochs=1)
    configure_runtime(config)
    train = make_dataset(steps * batch, history, "train")
    check = make_dataset(1, 1, "check")
    seconds: dict[str, list[float]] = {name: [] for name in SETTINGS}
    lifecycle: list[float] = []
    # Validation costs the same in every setting, so it is left out of the timing.
    evaluated = [0.0]
    evaluate = supervised.evaluate_supervised

    def timed(*arguments):
        started = time.perf_counter()
        result = evaluate(*arguments)
        evaluated[0] = time.perf_counter() - started
        return result

    supervised.evaluate_supervised = timed
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            for number in range(rounds + 1):
                shift = number % len(SETTINGS)
                for name in SETTINGS[shift:] + SETTINGS[:shift]:
                    agents = build_seat_agents(7, 100, ModelConfig())
                    seat = agents["A1"]
                    policy = TrainablePolicy(seat.transformer, seat.actor, seat.critic)
                    policy.to(torch.device(device))
                    opened = time.perf_counter()
                    logger = None
                    if name != "none":
                        logger = ExperimentLogger(
                            Path(folder),
                            config.to_dict(),
                            observability=ObservabilityConfig(wandb_mode=name),
                            device=torch.device(device),
                        )
                    started = time.perf_counter()
                    supervised.train_supervised(
                        policy, train, check, config, torch.device(device), logger=logger
                    )
                    ended = time.perf_counter()
                    if logger is not None:
                        logger.close()
                    if number == 0:
                        continue  # Warm-up.
                    seconds[name].append((ended - started - evaluated[0]) / steps)
                    if name == "offline":
                        lifecycle.append(started - opened + time.perf_counter() - ended)
    finally:
        supervised.evaluate_supervised = evaluate
    base = statistics.median(seconds["none"])
    return {
        "device": device,
        "steps": steps,
        "rounds": rounds,
        "batchSize": batch,
        "historyLength": history,
        "stepMilliseconds": {
            name: round(1000 * statistics.median(values), 3) for name, values in seconds.items()
        },
        "overheadPercent": {
            name: round(100 * (statistics.median(seconds[name]) / base - 1), 2)
            for name in SETTINGS[1:]
        },
        "baselineSpreadPercent": round(
            100 * (max(seconds["none"]) - min(seconds["none"])) / base, 2
        ),
        "loggingMillisecondsPerStep": {mode: logging_cost(device, mode) for mode in SETTINGS[1:]},
        "offlineStartAndCloseSeconds": round(statistics.median(lifecycle), 2),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--history", type=int, default=128)
    options = parser.parse_args()
    report = measure(
        options.device, options.steps, options.rounds, options.batch_size, options.history
    )
    print(json.dumps(report, indent=2))
