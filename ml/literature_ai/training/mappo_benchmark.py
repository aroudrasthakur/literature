"""Measures MAPPO rollouts and updates on fixed games. Every game starts from the same weights.

    python -m literature_ai.training.mappo_benchmark --device cuda --output result.json

Throughput is measured without instrumentation. A separate game is then profiled
with timers that wait for the GPU, so its parts add up but it runs slower.
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import random
import statistics
import subprocess
import tempfile
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from literature_ai.data.encoding import EncodedView
from literature_ai.environments import bridge as bridge_module
from literature_ai.environments.pettingzoo_env import LiteratureAECEnv
from literature_ai.inference.agent import LiteratureAgent
from literature_ai.models.config import ModelConfig
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training import runner
from literature_ai.training.checkpoints import save_training_checkpoint
from literature_ai.training.config import TrainingConfig, configure_runtime
from literature_ai.training.policy_batch import score_views
from literature_ai.training.rewards import RewardConfig, RewardTracker
from literature_ai.training.rollouts import collect_policy_rollout
from literature_ai.training.self_play import build_seat_agents

MEGABYTE = 2**20
FIRST_SEED = 100


class Timers:
    """Seconds and calls by name. Nested names overlap, for example bridge and json."""

    def __init__(self, device: torch.device) -> None:
        self.cuda = device.type == "cuda"
        self.prefix = ""
        self.seconds: dict[str, float] = defaultdict(float)
        self.calls: dict[str, int] = defaultdict(int)
        self.rows: dict[str, int] = defaultdict(int)

    def now(self) -> float:
        if self.cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    def add(self, name: str, seconds: float, rows: int = 1) -> None:
        name = f"{self.prefix}{name}"
        self.seconds[name] += seconds
        self.calls[name] += 1
        self.rows[name] += rows

    def wrap(self, name: str, function: Callable) -> Callable:
        def timed(*args, **options):
            started = self.now()
            try:
                return function(*args, **options)
            finally:
                self.add(name, self.now() - started)

        return timed

    def report(self) -> dict[str, dict[str, float]]:
        return {
            name: {
                "seconds": round(self.seconds[name], 4),
                "calls": self.calls[name],
                "rows": self.rows[name],
            }
            for name in sorted(self.seconds)
        }


@contextmanager
def instrumented(timers: Timers, policy: TrainablePolicy) -> Iterator[None]:
    """Time the networks, the belief reconstruction, the bridge and its JSON."""
    hooks = []
    for name in ("transformer", "actor", "critic"):
        module, started = getattr(policy, name), []

        def before(_module, _args, started=started):
            started.append(timers.now())

        def after(_module, args, _output, name=name, started=started):
            timers.add(name, timers.now() - started.pop(), rows=args[0].shape[0])

        hooks += [module.register_forward_pre_hook(before), module.register_forward_hook(after)]
    request = bridge_module.EngineBridge.request
    observe = LiteratureAgent.observe_actor_input
    bridge_module.EngineBridge.request = timers.wrap("bridge", request)
    LiteratureAgent.observe_actor_input = timers.wrap("belief_reconstruction", observe)
    bridge_module.json = SimpleNamespace(
        dumps=timers.wrap("json", json.dumps), loads=timers.wrap("json", json.loads)
    )
    try:
        yield
    finally:
        bridge_module.EngineBridge.request = request
        LiteratureAgent.observe_actor_input = observe
        bridge_module.json = json
        for hook in hooks:
            hook.remove()


class Usage:
    """Samples CPU, RAM and GPU use in the background."""

    def __init__(self, device: torch.device) -> None:
        self.samples: dict[str, list[float]] = defaultdict(list)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._gpu: subprocess.Popen | None = None
        if device.type == "cuda":
            query = ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
            try:
                self._gpu = subprocess.Popen(
                    [*query, "-lms", "500"], stdout=subprocess.PIPE, text=True
                )
            except OSError:
                self._gpu = None

    def _run(self) -> None:
        try:
            import psutil
        except ImportError:
            return
        process = psutil.Process()
        process.cpu_percent()
        while not self._stop.wait(0.25):
            self.samples["process_cpu_percent"].append(process.cpu_percent())
            self.samples["process_ram_mb"].append(process.memory_info().rss / MEGABYTE)
            self.samples["machine_cpu_percent"].append(psutil.cpu_percent())
            engines = 0
            for child in process.children(recursive=True):
                try:
                    if "node" in child.name().lower():
                        engines += child.memory_info().rss
                except psutil.Error:
                    continue
            self.samples["engine_ram_mb"].append(engines / MEGABYTE)

    def __enter__(self) -> Usage:
        self._thread.start()
        return self

    def __exit__(self, *_error: object) -> None:
        self._stop.set()
        self._thread.join()
        if self._gpu is not None:
            self._gpu.terminate()
            output, _ = self._gpu.communicate()
            values = [line.strip() for line in output.splitlines()]
            self.samples["gpu_percent"] = [float(value) for value in values if value.isdigit()]

    def report(self) -> dict[str, float]:
        return {
            f"{name}_{kind}": round(function(values), 1)
            for name, values in self.samples.items()
            if values
            for kind, function in (("mean", statistics.mean), ("peak", max))
        }


def run_benchmark(
    device_name: str = "cpu",
    games: int = 3,
    epochs: int = 4,
    batch_size: int = 64,
    decisions: int = 5000,
    model: str | None = None,
    profile: bool = True,
) -> dict[str, Any]:
    config = TrainingConfig(
        stage="mappo",
        device=device_name,
        seed=FIRST_SEED,
        max_decisions=decisions,
        max_transitions_per_game=5000,
        ppo_epochs=epochs,
        batch_size=batch_size,
        cpu_threads=4,
        model_config_path=model,
    )
    configure_runtime(config)
    device = torch.device(device_name)
    model_config = ModelConfig.load(model) if model else ModelConfig()
    agents = build_seat_agents(config.seed, 100, model_config)
    first = agents["A1"]
    policy = TrainablePolicy(first.transformer, first.actor, first.critic).to(device)
    initial = copy.deepcopy(policy.state_dict())
    tracker = RewardTracker(RewardConfig.load("r1"))
    env = LiteratureAECEnv(config.max_transitions_per_game)

    views: list[EncodedView] = []

    def now() -> float:
        if device.type == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

    def play(seed: int, limit: int, timers: Timers | None = None) -> dict[str, float]:
        policy.load_state_dict(initial)
        optimizers = runner._rl_optimizers(policy, config)
        settings = TrainingConfig.from_dict({**config.to_dict(), "maxDecisions": limit})
        if timers is not None:
            timers.prefix = "rollout/"
        started = now()
        buffer = collect_policy_rollout(
            env,
            agents,
            policy,
            tracker,
            settings,
            "benchmark",
            random.Random(seed),
            device,
            seed=seed,
        )
        middle = now()
        if timers is not None:
            timers.prefix = "ppo/"
        stats = runner._optimize_buffer(policy, buffer, config, *optimizers, device)
        ended = now()
        views[:] = [record.view for record in buffer.records]
        return {
            "decisions": len(buffer.records),
            "transitions": buffer.transition_count,
            "finished": int(buffer.terminated),
            "rollout_seconds": middle - started,
            "ppo_seconds": ended - middle,
            "loss": stats["loss"],
        }

    try:
        play(FIRST_SEED - 1, 12)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        with Usage(device) as usage:
            runs = [play(FIRST_SEED + index, decisions) for index in range(games)]
        peak = torch.cuda.max_memory_allocated() / MEGABYTE if device.type == "cuda" else None
        total = {key: sum(run[key] for run in runs) for key in runs[0]}
        seconds = total["rollout_seconds"] + total["ppo_seconds"]
        result: dict[str, Any] = {
            "environment": {
                "platform": platform.platform(),
                "processor": platform.processor(),
                "python": platform.python_version(),
                "torch": torch.__version__,
                "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
                "cpu_threads": torch.get_num_threads(),
            },
            "settings": {
                "games": games,
                "ppo_epochs": epochs,
                "batch_size": batch_size,
                "model": model_config.to_dict(),
            },
            "games": runs,
            "throughput": {
                "decisions_per_second": total["decisions"] / seconds,
                "transitions_per_second": total["transitions"] / seconds,
                "games_per_minute": 60 * games / seconds,
                "rollout_decisions_per_second": total["decisions"] / total["rollout_seconds"],
                "ppo_samples_per_second": epochs * total["decisions"] / total["ppo_seconds"],
                "rollout_seconds_per_game": total["rollout_seconds"] / games,
                "ppo_seconds_per_game": total["ppo_seconds"] / games,
            },
            "usage": {**usage.report(), "peak_vram_mb": peak},
        }
        if profile:
            result["inference_decisions_per_second"] = _inference_rates(policy, views, device, now)
            timers = Timers(device)
            with instrumented(timers, policy):
                timed = play(FIRST_SEED, decisions, timers)
            result["profile"] = {"game": timed, "parts": timers.report()}
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "checkpoint.pt"
                started = now()
                save_training_checkpoint(
                    path,
                    policy,
                    config,
                    policy.config,
                    1,
                    "benchmark",
                    *_optimizers(policy, config),
                )
                result["checkpoint"] = {
                    "save_seconds": now() - started,
                    "megabytes": path.stat().st_size / MEGABYTE,
                }
    finally:
        env.close()
    return result


def _inference_rates(
    policy: TrainablePolicy,
    views: list[EncodedView],
    device: torch.device,
    now: Callable[[], float],
) -> dict[str, float]:
    """Decisions per second by batch size, for environments that would run side by side."""
    views = views[: min(len(views), 192)]
    rates = {}
    for size in (1, 6, 32, 64):
        seconds = []
        for _ in range(3):
            started = now()
            for start in range(0, len(views), size):
                score_views(policy, views[start : start + size], device)
            seconds.append(now() - started)
        rates[str(size)] = len(views) / statistics.median(seconds)
    return rates


def _optimizers(policy: TrainablePolicy, config: TrainingConfig):
    """Optimizers with state, as a real checkpoint has."""
    pair = runner._rl_optimizers(policy, config)
    for optimizer in pair:
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                parameter.grad = torch.zeros_like(parameter)
        optimizer.step()
        optimizer.zero_grad()
    return pair


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--games", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--decisions", type=int, default=5000, help="most decisions per game")
    parser.add_argument("--model", help="path of a model configuration")
    parser.add_argument("--no-profile", action="store_true", help="measure throughput only")
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    result = run_benchmark(
        options.device,
        options.games,
        options.epochs,
        options.batch_size,
        options.decisions,
        options.model,
        not options.no_profile,
    )
    text = json.dumps(result, indent=2)
    if options.output:
        options.output.parent.mkdir(parents=True, exist_ok=True)
        options.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
