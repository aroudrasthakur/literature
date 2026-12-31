"""Measures MAPPO throughput by the number of games that are played side by side.

    python -m literature_ai.training.parallel_benchmark --device cuda --output result.json

Every environment count plays complete games from the same seeds with the same starting
weights, and then makes one PPO update on them. One environment uses the original
single-game path. A count of E plays at least E games, so that every environment starts
filled; as in training, the last games of an update run in smaller batches.

The engine processes are measured on their own as well, with random legal moves and no
network. Results of one machine say little about another, so run this on Kaggle too.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import random
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

from literature_ai.contracts.seats import SEAT_IDS
from literature_ai.data.training_view import ego_action_to_engine, enumerate_ego_candidates
from literature_ai.environments.bridge import BridgePool
from literature_ai.environments.pettingzoo_env import LiteratureAECEnv
from literature_ai.models.config import ModelConfig
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training import runner
from literature_ai.training.checkpoints import save_training_checkpoint
from literature_ai.training.config import TrainingConfig, configure_runtime
from literature_ai.training.mappo_benchmark import FIRST_SEED, MEGABYTE, Usage, _optimizers
from literature_ai.training.parallel import GameSpec, ParallelCollector
from literature_ai.training.rewards import RewardConfig, RewardTracker
from literature_ai.training.rollouts import collect_policy_rollout
from literature_ai.training.self_play import build_seat_agents

RATINGS = dict.fromkeys(SEAT_IDS, 100)


def _median(rows: list[dict[str, float]]) -> dict[str, float]:
    return {key: statistics.median(row[key] for row in rows) for key in rows[0]}


def bridge_benchmark(environments: int, workers: int, decisions: int = 1500) -> dict[str, float]:
    """The engine alone: random legal moves, with the time to read its answers."""
    rng = random.Random(1)
    pool = BridgePool(workers)
    waiting = opening = 0.0
    played = opened = 0
    try:

        def open_game(env: int) -> dict[str, Any]:
            nonlocal opened
            opened += 1
            return {
                "op": "open",
                "env": env,
                "seed": opened,
                "ratings": [100] * 6,
                "limit": 2000,
            }

        def exchange(requests: list[dict[str, Any]]) -> list[tuple[int, dict[str, Any]]]:
            asked = []
            for worker, bridge in enumerate(pool.bridges):
                own = [item for item in requests if item["env"] % workers == worker]
                if own:
                    bridge.send_batch(own)
                    asked.append((bridge, [item["env"] for item in own]))
            return [
                pair
                for bridge, numbers in asked
                for pair in zip(numbers, bridge.receive_batch(numbers), strict=True)
            ]

        exchange([open_game(env) for env in range(environments)])
        started = time.perf_counter()
        answers = exchange([open_game(env) for env in range(environments)])
        opening = time.perf_counter() - started
        while played < decisions:
            requests = []
            for env, answer in answers:
                following = answer["next"]
                if following is None:
                    requests.append(open_game(env))
                    continue
                legal = enumerate_ego_candidates(following["actorInput"]["legalActions"])
                action = ego_action_to_engine(following["seat"], rng.choice(legal).payload)
                requests.append(
                    {"op": "play", "env": env, "seat": following["seat"], "action": action}
                )
                played += 1
            started = time.perf_counter()
            answers = exchange(requests)
            waiting += time.perf_counter() - started
        size = statistics.fmean(len(json.dumps(answer)) for _env, answer in answers)
        text = json.dumps([answer for _env, answer in answers])
        started = time.perf_counter()
        for _ in range(5):
            json.loads(text)
        parsing = (time.perf_counter() - started) / 5 / len(answers)
    finally:
        pool.close()
    return {
        "decisions_per_second": played / waiting,
        "milliseconds_per_decision": 1000 * waiting / played,
        "json_parsing_milliseconds": 1000 * parsing,
        "kilobytes_per_answer": size / 1024,
        "open_milliseconds_per_game": 1000 * opening / environments,
    }


def run_benchmark(
    device_name: str = "cpu",
    environments: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64),
    workers: int = 2,
    games: int = 8,
    repeats: int = 2,
    epochs: int = 4,
    batch_size: int = 256,
    decisions: int = 5000,
    model: str | None = None,
    bridge: bool = True,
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
    cuda = device.type == "cuda"
    model_config = ModelConfig.load(model) if model else ModelConfig()
    agents = build_seat_agents(config.seed, 100, model_config)
    first = agents["A1"]
    policy = TrainablePolicy(first.transformer, first.actor, first.critic).to(device)
    initial = copy.deepcopy(policy.state_dict())

    def now() -> float:
        if cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    def one_run(count: int, processes: int) -> dict[str, float]:
        policy.load_state_dict(initial)
        optimizers = runner._rl_optimizers(policy, config)
        seeds = range(FIRST_SEED, FIRST_SEED + max(count, games))
        waiting, scoring, batch = 0.0, 0.0, 1.0
        if count == 1:
            env = LiteratureAECEnv(config.max_transitions_per_game)
            tracker = RewardTracker(RewardConfig.load("r1"))

            def play(seed: int, settings: TrainingConfig):
                return collect_policy_rollout(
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

            try:
                play(1, TrainingConfig(max_decisions=5))
                started = now()
                buffers = [play(seed, config) for seed in seeds]
                middle = now()
            finally:
                env.close()
        else:
            collector = ParallelCollector(count, processes, config.max_transitions_per_game)
            try:
                warmup = [GameSpec(seed, f"w{seed}", RATINGS) for seed in range(count)]
                collector.collect(warmup, policy, TrainingConfig(max_decisions=5), "warm", device)
                specs = [GameSpec(seed, f"g{seed}", RATINGS) for seed in seeds]
                started = now()
                collected = collector.collect(specs, policy, config, "benchmark", device)
                middle = now()
                stats = collector.stats
            finally:
                collector.close()
            assert collected is not None
            buffers = collected
            waiting, scoring = stats.bridge_seconds, stats.inference_seconds
            batch = stats.mean_batch
        updating = now()
        runner._optimize_buffer(policy, buffers, config, *optimizers, device)
        update = now() - updating
        rollout = middle - started
        made = sum(len(buffer.records) for buffer in buffers)
        transitions = sum(buffer.transition_count for buffer in buffers)
        total = rollout + update
        return {
            "games": len(buffers),
            "finished": sum(buffer.terminated for buffer in buffers),
            "decisions": made,
            "transitions": transitions,
            "rollout_seconds": rollout,
            "ppo_seconds": update,
            "rollout_decisions_per_second": made / rollout,
            "rollout_transitions_per_second": transitions / rollout,
            "decisions_per_second": made / total,
            "transitions_per_second": transitions / total,
            "games_per_minute": 60 * len(buffers) / total,
            "ppo_samples_per_second": epochs * made / update,
            "mean_inference_batch": batch,
            "bridge_wait_milliseconds_per_decision": 1000 * waiting / made,
            "inference_milliseconds_per_decision": 1000 * scoring / made,
        }

    rows = {}
    for count in environments:
        processes = min(workers, count)
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        with Usage(device) as usage:
            runs = [one_run(count, processes) for _ in range(repeats)]
        rates = [run["decisions_per_second"] for run in runs]
        rows[str(count)] = {
            "workers": processes,
            **_median(runs),
            "decisions_per_second_range": [min(rates), max(rates)],
            "usage": {
                **usage.report(),
                "peak_vram_mb": torch.cuda.max_memory_allocated() / MEGABYTE if cuda else None,
            },
        }
        print(f"{count} environments: {rows[str(count)]['decisions_per_second']:.0f}/s", flush=True)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "checkpoint.pt"
        started = now()
        save_training_checkpoint(
            path, policy, config, policy.config, 1, "benchmark", *_optimizers(policy, config)
        )
        saving = now() - started
        size = path.stat().st_size / MEGABYTE
    return {
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name() if cuda else "cpu",
            "cpu_threads": torch.get_num_threads(),
        },
        "settings": {
            "smallest_number_of_games": games,
            "repeats": repeats,
            "ppo_epochs": epochs,
            "batch_size": batch_size,
            "model": model_config.to_dict(),
        },
        "environments": rows,
        "bridge": {
            f"{count} environments, {processes} processes": bridge_benchmark(count, processes)
            for count, processes in ((1, 1), (8, 1), (32, 1), (32, 2), (32, 4))
        }
        if bridge
        else {},
        "checkpoint": {"save_seconds": saving, "megabytes": size},
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--environments", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64], metavar="N"
    )
    parser.add_argument("--workers", type=int, default=2, help="engine processes")
    parser.add_argument("--games", type=int, default=8, help="fewest games for each count")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--decisions", type=int, default=5000, help="most decisions per game")
    parser.add_argument("--model", help="path of a model configuration")
    parser.add_argument("--no-bridge", action="store_true", help="skip the engine on its own")
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    result = run_benchmark(
        options.device,
        tuple(options.environments),
        options.workers,
        options.games,
        options.repeats,
        options.epochs,
        options.batch_size,
        options.decisions,
        options.model,
        not options.no_bridge,
    )
    text = json.dumps(result, indent=2)
    if options.output:
        options.output.parent.mkdir(parents=True, exist_ok=True)
        options.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
