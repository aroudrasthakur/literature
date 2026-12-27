from __future__ import annotations

import json
import platform
import random
import time
from pathlib import Path
from typing import Any

import torch

from literature_ai.contracts.actions import enumerate_legal_candidates
from literature_ai.contracts.observation import parse_observation
from literature_ai.environments.bridge import EngineBridge
from literature_ai.environments.pettingzoo_env import LiteratureAECEnv
from literature_ai.models.config import ModelConfig
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training.config import TrainingConfig
from literature_ai.training.rewards import RewardConfig, RewardTracker
from literature_ai.training.rollouts import collect_policy_rollout
from literature_ai.training.self_play import build_seat_agents


def _elapsed(callback, repeats: int) -> float:
    started = time.perf_counter()
    for _ in range(repeats):
        callback()
    return (time.perf_counter() - started) / max(repeats, 1)


def run_throughput_benchmark(output_path: str | Path | None = None) -> dict[str, Any]:
    metadata = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cpu_threads": torch.get_num_threads(),
    }
    engine = EngineBridge()
    try:
        status = engine.reset(3, "bench-engine")
        engine_step = _elapsed(lambda: engine.status(), 20)
        seat = (status.get("eligibleSeats") or ["A1"])[0]
        observation = engine.observe(seat)
        critic_payload = engine.critic(seat)
    finally:
        engine.close()

    bridge = EngineBridge()
    try:
        bridge.reset(3, "bench-bridge")
        bridge_observe = _elapsed(lambda: bridge.observe("A1"), 10)
    finally:
        bridge.close()

    agents = build_seat_agents(3, 100, ModelConfig())
    policy = TrainablePolicy(agents["A1"].transformer, agents["A1"].actor, agents["A1"].critic)
    parsed = parse_observation(observation)
    acting = agents[parsed.player_id]
    observe_time = _elapsed(lambda: acting.observe(parsed), 4)
    reconstruction = acting.observe(parsed)
    candidates = enumerate_legal_candidates(parsed)
    device = torch.device("cpu")
    actor_time = _elapsed(
        lambda: policy.score_candidates(
            parsed,
            reconstruction.observation_repr,
            reconstruction.card_repr,
            torch.tensor(reconstruction.beliefs.ownership, dtype=torch.float32),
            torch.tensor(reconstruction.beliefs.set_beliefs, dtype=torch.float32),
            torch.tensor(reconstruction.features.values, dtype=torch.float32),
            1.0,
            candidates,
            device,
        ),
        4,
    )
    from literature_ai.training.rollouts import critic_from_bridge

    critic_time = _elapsed(lambda: policy.value(critic_from_bridge(critic_payload, 1.0), device), 4)

    config = TrainingConfig(max_decisions=3, max_transitions_per_game=8, max_updates=1)
    env = LiteratureAECEnv(max_transitions=8)
    try:
        started = time.perf_counter()
        buffer = collect_policy_rollout(
            env,
            agents,
            policy,
            RewardTracker(RewardConfig.load("r1")),
            config,
            "benchmark",
            random.Random(3),
            device,
            seed=3,
        )
        rollout_seconds = time.perf_counter() - started
    finally:
        env.close()

    result = {
        "metadata": metadata,
        "engine_status_seconds": engine_step,
        "bridge_observe_seconds": bridge_observe,
        "observation_reconstruction_seconds": observe_time,
        "actor_inference_seconds": actor_time,
        "critic_inference_seconds": critic_time,
        "rollout_seconds": rollout_seconds,
        "rollout_decisions": len(buffer.records),
        "rollout_decisions_per_second": len(buffer.records) / max(rollout_seconds, 1e-6),
        "note": "Bounded CPU measurements only; do not extrapolate to production training time.",
    }
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> int:
    print(json.dumps(run_throughput_benchmark(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
