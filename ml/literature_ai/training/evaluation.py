from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import torch

from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.seats import SEAT_IDS
from literature_ai.data.dataset import InMemorySupervisedDataset
from literature_ai.environments.pettingzoo_env import LiteratureAECEnv
from literature_ai.models.config import ModelConfig
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training.checkpoints import load_training_checkpoint
from literature_ai.training.config import TrainingConfig
from literature_ai.training.population import OpponentPopulation, OpponentSpec
from literature_ai.training.rewards import RewardConfig, RewardTracker
from literature_ai.training.rollouts import collect_policy_rollout
from literature_ai.training.self_play import (
    assign_match_controllers,
    build_match_runtime,
    build_seat_agents,
    rotate_seats,
)
from literature_ai.training.supervised import evaluate_supervised


def evaluate_ownership(
    policy: TrainablePolicy,
    dataset: InMemorySupervisedDataset,
    config: TrainingConfig,
    device,
) -> dict[str, float]:
    return evaluate_supervised(policy, dataset, config, device)


def summarize_match_outcomes(results: list[dict[str, Any]]) -> dict[str, float]:
    completed = [item for item in results if item.get("status") == "completed"]
    truncated = [item for item in results if item.get("status") == "truncated"]
    failed = [item for item in results if item.get("status") == "failed"]
    wins = [item for item in completed if item.get("winner") == "A"]
    return {
        "matches": float(len(results)),
        "completed": float(len(completed)),
        "truncated": float(len(truncated)),
        "failed": float(len(failed)),
        "team_a_wins": float(len(wins)),
        "completion_rate": len(completed) / max(len(results), 1),
        "truncation_rate": len(truncated) / max(len(results), 1),
        "team_win_rate": len(wins) / max(len(completed), 1),
    }


def _parameter_digest(policy: TrainablePolicy) -> str:
    hasher = hashlib.sha256()
    for module in (policy.transformer, policy.actor, policy.critic):
        for tensor in module.state_dict().values():
            hasher.update(tensor.detach().cpu().numpy().tobytes())
    return hasher.hexdigest()


def load_evaluation_profile(name: str, root: Path | None = None) -> dict[str, Any]:
    base = root or Path(__file__).resolve().parents[2] / "configs" / "evaluation"
    path = base / f"{name}.json"
    if not path.exists():
        alt = (
            Path(__file__).resolve().parents[3] / "evals" / "ai" / "configurations" / f"{name}.json"
        )
        path = alt if alt.exists() else path
    if not path.exists():
        raise ContractError(f"evaluation profile is missing: {name}")
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_checkpoint(
    checkpoint: str | None,
    profile: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, Any]:
    started = time.time()
    config = TrainingConfig.from_dict(
        {
            "stage": "mappo",
            "device": "cpu",
            "seed": int(profile.get("seed", 11)),
            "maxDecisions": int(profile.get("maxDecisions", 8)),
            "maxTransitionsPerGame": int(profile.get("maxTransitionsPerGame", 16)),
            "maxGames": int(profile.get("maxGames", 1)),
            "maxUpdates": 1,
            "allowRandomInit": True,
        }
    )
    agents = build_seat_agents(config.seed, int(profile.get("difficulty", 100)), ModelConfig())
    policy = TrainablePolicy(agents["A1"].transformer, agents["A1"].actor, agents["A1"].critic)
    if checkpoint:
        payload = load_training_checkpoint(checkpoint)
        policy.transformer.load_state_dict(payload["transformer"])
        policy.actor.load_state_dict(payload["actor"])
        policy.critic.load_state_dict(payload["critic"])
    policy.set_eval_mode()
    before = _parameter_digest(policy)
    population = OpponentPopulation()
    population.add(OpponentSpec("current", "current"))
    if profile.get("includeRandom", True):
        population.add(OpponentSpec("random-legal", "random"))
    env = LiteratureAECEnv(max_transitions=config.max_transitions_per_game)
    tracker = RewardTracker(RewardConfig.load(str(profile.get("rewardConfig", "r1"))))
    matches: list[dict[str, Any]] = []
    request_attempts = 0
    request_successes = 0
    illegal_actions = 0
    timeouts = 0
    try:
        for game_index in range(config.max_games):
            rotation = game_index % len(SEAT_IDS)
            assignment = assign_match_controllers(population, game_index, rotation=rotation)
            seat_rngs = {
                seat: random.Random(config.seed + 1000 * index + game_index)
                for index, seat in enumerate(SEAT_IDS)
            }
            match_agents, controllers, controlled = build_match_runtime(
                assignment,
                policy,
                agents,
                config,
                torch.device("cpu"),
                {},
                seat_rngs,
            )
            try:
                buffer = collect_policy_rollout(
                    env,
                    match_agents,
                    policy,
                    tracker,
                    config,
                    policy_version="evaluation",
                    rng=random.Random(config.seed + game_index),
                    device=torch.device("cpu"),
                    current_policy_seats=controlled,
                    seed=int(profile.get("seed", 11)) + game_index,
                    controllers=controllers or None,
                )
            except ContractError as error:
                matches.append(
                    {
                        "status": "failed",
                        "error": str(error),
                        "seed": int(profile.get("seed", 11)) + game_index,
                    }
                )
                continue
            status = "completed" if buffer.terminated else "truncated"
            winner = None
            if buffer.terminated and buffer.transition_rewards:
                last = buffer.transition_rewards[-1]
                winner = "A" if last.get("A1", 0.0) > 0 else "B"
            for record in buffer.records:
                action = record.candidates[record.selected_index]
                if action.get("type") == "REQUEST_CARD":
                    request_attempts += 1
            matches.append(
                {
                    "status": status,
                    "winner": winner,
                    "decisions": len(buffer.records),
                    "transitions": buffer.transition_count,
                    "boundary": buffer.boundary_reason,
                    "rotation": list(rotate_seats(rotation)),
                    "seed": int(profile.get("seed", 11)) + game_index,
                }
            )
    finally:
        env.close()
    after = _parameter_digest(policy)
    if before != after:
        raise ContractError("evaluation updated policy parameters")
    summary = summarize_match_outcomes(matches)
    summary.update(
        {
            "request_attempts": float(request_attempts),
            "request_successes": float(request_successes),
            "illegal_action_rate": illegal_actions
            / max(sum(item.get("decisions", 0) for item in matches), 1),
            "timeout_frequency": float(timeouts),
            "average_match_length": sum(item.get("transitions", 0) for item in matches)
            / max(len(matches), 1),
            "wall_clock_seconds": time.time() - started,
            "parameters_unchanged": True,
        }
    )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    payload = {"profile": profile, "matches": matches, "summary": summary}
    (destination / "evaluation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
