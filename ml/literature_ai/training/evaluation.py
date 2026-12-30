from __future__ import annotations

import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch

from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.seats import SEAT_IDS, team_of
from literature_ai.data.dataset import InMemorySupervisedDataset
from literature_ai.environments.pettingzoo_env import LiteratureAECEnv
from literature_ai.models.config import ModelConfig
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training.checkpoints import (
    check_actor_ownership_semantics,
    load_training_checkpoint,
)
from literature_ai.training.config import TrainingConfig
from literature_ai.training.metrics import ExperimentLogger
from literature_ai.training.population import OpponentSpec
from literature_ai.training.rewards import RewardConfig, RewardTracker
from literature_ai.training.rollout_buffer import RolloutBuffer
from literature_ai.training.rollouts import collect_policy_rollout
from literature_ai.training.self_play import build_match_runtime, build_seat_agents
from literature_ai.training.supervised import evaluate_supervised

EVALUATION_SEED_OFFSET = 1_000_000
SUPPORTED_MODES = ("vs_random", "vs_historical", "vs_heuristic", "mixed")


def evaluate_ownership(
    policy: TrainablePolicy,
    dataset: InMemorySupervisedDataset,
    config: TrainingConfig,
    device,
) -> dict[str, float]:
    return evaluate_supervised(policy, dataset, config, device)


def wilson_interval(wins: int, total: int, z: float = 1.96) -> dict[str, float] | None:
    if total <= 0:
        return None
    phat = wins / total
    denom = 1.0 + z * z / total
    center = (phat + z * z / (2 * total)) / denom
    margin = z * math.sqrt((phat * (1 - phat) + z * z / (4 * total)) / total) / denom
    return {"low": max(0.0, center - margin), "high": min(1.0, center + margin)}


def unavailable(reason: str) -> dict[str, Any]:
    return {"value": None, "status": "unavailable", "reason": reason}


def summarize_match_outcomes(
    results: list[dict[str, Any]],
    evaluated_team_key: str = "evaluated_team",
) -> dict[str, Any]:
    completed = [item for item in results if item.get("status") == "completed"]
    truncated = [item for item in results if item.get("status") == "truncated"]
    failed = [item for item in results if item.get("status") == "failed"]
    wins = [
        item
        for item in completed
        if item.get("winner") is not None and item.get("winner") == item.get(evaluated_team_key)
    ]
    losses = [
        item
        for item in completed
        if item.get("winner") is not None and item.get("winner") != item.get(evaluated_team_key)
    ]
    win_rate = None if not completed else len(wins) / len(completed)
    return {
        "matches": len(results),
        "completed": len(completed),
        "truncated": len(truncated),
        "failed": len(failed),
        "games_won": len(wins),
        "games_lost": len(losses),
        "evaluated_win_rate": win_rate,
        "evaluated_win_rate_ci": None
        if not completed
        else wilson_interval(len(wins), len(completed)),
        "completion_rate": len(completed) / max(len(results), 1),
        "truncation_rate": len(truncated) / max(len(results), 1),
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


def load_evaluation_policy(
    checkpoint: str | None, seed: int
) -> tuple[TrainablePolicy, dict, ModelConfig]:
    if checkpoint:
        payload = load_training_checkpoint(checkpoint)
        check_actor_ownership_semantics(payload)
        model_config = ModelConfig.from_dict(payload["modelConfig"])
        agents = build_seat_agents(seed, 100, model_config)
        policy = TrainablePolicy(agents["A1"].transformer, agents["A1"].actor, agents["A1"].critic)
        if policy.config.to_dict() != model_config.to_dict():
            raise ContractError("evaluation policy architecture does not match the checkpoint")
        policy.transformer.load_state_dict(payload["transformer"])
        policy.actor.load_state_dict(payload["actor"])
        policy.critic.load_state_dict(payload["critic"])
        return policy, agents, model_config
    model_config = ModelConfig()
    agents = build_seat_agents(seed, 100, model_config)
    policy = TrainablePolicy(agents["A1"].transformer, agents["A1"].actor, agents["A1"].critic)
    return policy, agents, model_config


def resolve_evaluation_mode(profile: dict[str, Any]) -> str:
    if profile.get("mode"):
        return str(profile["mode"])
    if profile.get("includeRandom", True):
        return "vs_random"
    return "vs_random"


def mode_assignment(
    mode: str,
    swap: bool,
    historical: str | None,
    rotation: int = 0,
) -> dict[str, OpponentSpec]:
    evaluated_team = "B" if swap else "A"
    assignment: dict[str, OpponentSpec] = {}
    rotated = SEAT_IDS[rotation % len(SEAT_IDS) :] + SEAT_IDS[: rotation % len(SEAT_IDS)]
    mixed_current = set(rotated[:2])
    for seat in SEAT_IDS:
        if mode == "mixed":
            current = seat in mixed_current
            assignment[seat] = OpponentSpec(
                "current" if current else "random-legal",
                "current" if current else "random",
            )
            continue
        evaluated = team_of(seat) == evaluated_team
        if evaluated:
            assignment[seat] = OpponentSpec("current", "current")
        elif mode == "vs_random":
            assignment[seat] = OpponentSpec("random-legal", "random")
        elif mode == "vs_historical":
            if not historical:
                raise ContractError("historical evaluation requires a historical checkpoint")
            assignment[seat] = OpponentSpec("historical", "checkpoint", checkpoint=historical)
        elif mode == "vs_heuristic":
            raise ContractError("heuristic evaluation is unavailable")
        else:
            raise ContractError(f"unsupported evaluation mode: {mode}")
    return assignment


def measure_gameplay_metrics(buffer: RolloutBuffer) -> dict[str, Any]:
    request_attempts = 0
    declaration_attempts = 0
    vote_attempts = 0
    for record in buffer.records:
        action = record.candidates[record.selected_index]
        action_type = action.get("type")
        if action_type == "REQUEST_CARD":
            request_attempts += 1
        elif action_type == "SUBMIT_DECLARATION":
            declaration_attempts += 1
        elif action_type == "CAST_VOTE":
            vote_attempts += 1
    successes = 0
    failures = 0
    seen_requests: set[tuple[object, ...]] = set()
    declaration_results = 0
    correct_declarations = 0
    incorrect_declarations = 0
    vote_results = 0
    previous_awards = 0
    for snapshot in buffer.public_log:
        latest = snapshot.get("latestRequest")
        if latest:
            key = (
                latest.get("requesterId"),
                latest.get("targetId"),
                latest.get("cardId"),
                latest.get("outcome"),
            )
            if key not in seen_requests:
                seen_requests.add(key)
                if latest.get("outcome") == "success":
                    successes += 1
                elif latest.get("outcome") == "failure":
                    failures += 1
        awards = snapshot.get("awardedSets") or []
        event = snapshot.get("currentPublicEvent") or {}
        kind = event.get("kind")
        if kind == "declaration_result":
            declaration_results += 1
            if len(awards) > previous_awards:
                correct_declarations += 1
            else:
                incorrect_declarations += 1
        if kind == "vote_result":
            vote_results += 1
        previous_awards = len(awards)
    measured_requests = successes + failures
    request_success_rate = None if measured_requests == 0 else successes / measured_requests
    if declaration_attempts == 0 and declaration_results == 0:
        declaration_accuracy = None
    elif declaration_results == 0:
        declaration_accuracy = None
    else:
        declaration_accuracy = correct_declarations / declaration_results
    decisions = len(buffer.records)
    return {
        "request_attempts": request_attempts,
        "successful_requests": successes if measured_requests or request_attempts == 0 else None,
        "failed_requests": failures if measured_requests or request_attempts == 0 else None,
        "request_success_rate": request_success_rate,
        "declaration_attempts": declaration_attempts,
        "correct_declarations": (
            None if declaration_results == 0 and declaration_attempts else correct_declarations
        ),
        "incorrect_declarations": None
        if declaration_results == 0 and declaration_attempts
        else incorrect_declarations,
        "declaration_accuracy": declaration_accuracy,
        "vote_attempts": vote_attempts,
        "vote_results": vote_results if vote_attempts or vote_results else 0,
        "voting_outcomes": None
        if vote_attempts and vote_results == 0
        else {"attempts": vote_attempts, "results": vote_results},
        "illegal_actions": buffer.illegal_action_count,
        "illegal_action_rate": None if decisions == 0 else buffer.illegal_action_count / decisions,
        "timeouts": buffer.timeout_count,
        "decisions": decisions,
        "transitions": buffer.transition_count,
    }


EVALUATION_METRICS = {
    "evaluated_win_rate": "win_rate",
    **{
        name: name
        for name in (
            "matches completed truncated failed completion_rate truncation_rate "
            "request_success_rate declaration_accuracy average_sets_won average_sets_lost "
            "average_set_difference average_completed_game_length average_decisions "
            "illegal_action_rate timeout_frequency inference_latency_seconds wall_clock_seconds"
        ).split()
    },
}


def evaluation_metrics(summary: dict[str, Any]) -> dict[str, float]:
    """The measured fields of a summary. Fields that are null were not measured."""
    metrics = {
        f"evaluation/{name}": summary[key]
        for key, name in EVALUATION_METRICS.items()
        if summary.get(key) is not None
    }
    interval = summary.get("evaluated_win_rate_ci")
    if interval:
        metrics["evaluation/win_rate_low"] = interval["low"]
        metrics["evaluation/win_rate_high"] = interval["high"]
    return metrics


def evaluate_checkpoint(
    checkpoint: str | None,
    profile: dict[str, Any],
    output_dir: str | Path,
    logger: ExperimentLogger | None = None,
) -> dict[str, Any]:
    started = time.time()
    mode = resolve_evaluation_mode(profile)
    if mode not in SUPPORTED_MODES:
        raise ContractError(f"unsupported evaluation mode: {mode}")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    if mode == "vs_heuristic":
        payload = {
            "profile": profile,
            "matches": [],
            "summary": {
                "mode": mode,
                "status": "unavailable",
                "reason": "heuristic agents are not implemented in this repository",
                "evaluated_win_rate": None,
            },
        }
        (destination / "evaluation.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        return payload
    seed = int(profile.get("seed", 11))
    config = TrainingConfig.from_dict(
        {
            "stage": "mappo",
            "device": "cpu",
            "seed": seed,
            "maxDecisions": int(profile.get("maxDecisions", 8)),
            "maxTransitionsPerGame": int(profile.get("maxTransitionsPerGame", 16)),
            "maxGames": int(profile.get("maxGames", 1)),
            "maxUpdates": 1,
            "allowRandomInit": True,
            "difficulty": int(profile.get("difficulty", 100)),
        }
    )
    policy, agents, model_config = load_evaluation_policy(checkpoint, config.seed)
    policy.set_eval_mode()
    before = _parameter_digest(policy)
    env = LiteratureAECEnv(max_transitions=config.max_transitions_per_game)
    tracker = RewardTracker(RewardConfig.load(str(profile.get("rewardConfig", "r1"))))
    matches: list[dict[str, Any]] = []
    totals = {
        "request_attempts": 0,
        "successful_requests": 0,
        "failed_requests": 0,
        "declaration_attempts": 0,
        "timeouts": 0,
        "illegal_actions": 0,
        "decisions": 0,
        "inference_seconds": 0.0,
    }
    measured_request_outcomes = 0
    swap_teams = bool(profile.get("swapTeams", True))
    rotate_seats = bool(profile.get("seatRotation", True))
    try:
        seeds = list(profile.get("seeds") or [seed + index for index in range(config.max_games)])
        for game_index, match_seed in enumerate(seeds):
            paired_hands: list[tuple[str, ...]] = []
            orientations = (False, True) if swap_teams and mode != "mixed" else (False,)
            rotations = (0, 1) if rotate_seats and mode == "mixed" else (game_index,)
            for swap in orientations:
                for rotation in rotations:
                    assignment = mode_assignment(
                        mode,
                        swap,
                        profile.get("historicalCheckpoint"),
                        rotation=rotation,
                    )
                    evaluated_team = "mixed" if mode == "mixed" else ("B" if swap else "A")
                    evaluation_seed = EVALUATION_SEED_OFFSET + int(match_seed)
                    seat_rngs = {
                        seat: random.Random(evaluation_seed * 17 + index)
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
                        difficulties={
                            seat: int(
                                profile.get(
                                    "opponentDifficulty"
                                    if assignment[seat].kind != "current"
                                    else "difficulty",
                                    profile.get("difficulty", 100),
                                )
                            )
                            for seat in SEAT_IDS
                        },
                        allow_zero_current=mode == "mixed",
                    )
                    env.reset(seed=evaluation_seed)
                    paired_hands.append(tuple(env.observe("A1")["ownHand"]))
                    try:
                        infer_started = time.perf_counter()
                        buffer = collect_policy_rollout(
                            env,
                            match_agents,
                            policy,
                            tracker,
                            config,
                            policy_version="evaluation",
                            rng=random.Random(evaluation_seed),
                            device=torch.device("cpu"),
                            current_policy_seats=controlled,
                            seed=evaluation_seed,
                            controllers=controllers,
                            seat_rngs=seat_rngs,
                            allow_zero_current=True,
                        )
                        totals["inference_seconds"] += time.perf_counter() - infer_started
                    except ContractError as error:
                        matches.append(
                            {
                                "status": "failed",
                                "error": str(error),
                                "seed": int(match_seed),
                                "evaluation_seed": evaluation_seed,
                                "swap": swap,
                                "rotation": rotation,
                                "mode": mode,
                            }
                        )
                        continue
                    status = "completed" if buffer.terminated else "truncated"
                    winner = buffer.winning_team_id if buffer.terminated else None
                    metrics = measure_gameplay_metrics(buffer)
                    totals["request_attempts"] += int(metrics["request_attempts"] or 0)
                    if metrics["successful_requests"] is not None:
                        totals["successful_requests"] += int(metrics["successful_requests"])
                        measured_request_outcomes += int(metrics["successful_requests"])
                    if metrics["failed_requests"] is not None:
                        totals["failed_requests"] += int(metrics["failed_requests"])
                        measured_request_outcomes += int(metrics["failed_requests"])
                    totals["declaration_attempts"] += int(metrics["declaration_attempts"] or 0)
                    totals["timeouts"] += int(metrics["timeouts"] or 0)
                    totals["illegal_actions"] += int(metrics["illegal_actions"] or 0)
                    totals["decisions"] += int(metrics["decisions"] or 0)
                    matches.append(
                        {
                            "status": status,
                            "winner": winner,
                            "evaluated_team": evaluated_team,
                            "scores": dict(buffer.final_scores),
                            "sets_won": buffer.final_scores.get(evaluated_team)
                            if evaluated_team in {"A", "B"}
                            else None,
                            "sets_lost": buffer.final_scores.get(
                                "B" if evaluated_team == "A" else "A"
                            )
                            if evaluated_team in {"A", "B"}
                            else None,
                            "boundary": buffer.boundary_reason,
                            "seed": int(match_seed),
                            "evaluation_seed": evaluation_seed,
                            "swap": swap,
                            "rotation": rotation,
                            "mode": mode,
                            "policy": "untrained-default" if checkpoint is None else checkpoint,
                            "opponent": mode,
                            "checkpoint_architecture": model_config.to_dict(),
                            "difficulties": dict(buffer.match_difficulties),
                            "retained_memory_sizes": dict(buffer.retained_memory_sizes),
                            "team_composition": {seat: assignment[seat].kind for seat in SEAT_IDS},
                            **metrics,
                        }
                    )
            if len(paired_hands) >= 2 and len(set(paired_hands)) != 1:
                raise ContractError("paired evaluation deals were not equivalent")
    finally:
        env.close()
    after = _parameter_digest(policy)
    if before != after:
        raise ContractError("evaluation updated policy parameters")
    attributable = [item for item in matches if item.get("evaluated_team") in {"A", "B"}]
    if mode == "mixed":
        summary: dict[str, Any] = {
            "matches": len(matches),
            "completed": sum(1 for item in matches if item.get("status") == "completed"),
            "truncated": sum(1 for item in matches if item.get("status") == "truncated"),
            "failed": sum(1 for item in matches if item.get("status") == "failed"),
            "evaluated_win_rate": None,
            "note": "Mixed-team results are not standalone model-versus-opponent win rates.",
        }
    else:
        summary = summarize_match_outcomes(attributable)
    completed = [item for item in matches if item.get("status") == "completed"]
    scored = [
        item
        for item in completed
        if item.get("evaluated_team") in {"A", "B"} and item.get("sets_won") is not None
    ]
    summary.update(
        {
            "mode": mode,
            "request_attempts": totals["request_attempts"],
            "successful_requests": totals["successful_requests"]
            if measured_request_outcomes or totals["request_attempts"] == 0
            else None,
            "failed_requests": totals["failed_requests"]
            if measured_request_outcomes or totals["request_attempts"] == 0
            else None,
            "request_success_rate": None
            if measured_request_outcomes == 0
            else totals["successful_requests"] / measured_request_outcomes,
            "declaration_attempts": totals["declaration_attempts"],
            "declaration_accuracy": None,
            "illegal_actions": totals["illegal_actions"],
            "illegal_action_rate": None
            if totals["decisions"] == 0
            else totals["illegal_actions"] / totals["decisions"],
            "timeouts": totals["timeouts"],
            "timeout_frequency": None if not matches else totals["timeouts"] / len(matches),
            "average_sets_won": None
            if not scored
            else sum(int(item["sets_won"]) for item in scored) / len(scored),
            "average_sets_lost": None
            if not scored
            else sum(int(item["sets_lost"]) for item in scored) / len(scored),
            "average_set_difference": None
            if not scored
            else sum(int(item["sets_won"]) - int(item["sets_lost"]) for item in scored)
            / len(scored),
            "average_completed_game_length": None
            if not completed
            else sum(item.get("transitions", 0) for item in completed) / len(completed),
            "average_decisions": None if not matches else totals["decisions"] / len(matches),
            "inference_latency_seconds": totals["inference_seconds"] / max(totals["decisions"], 1),
            "match_completion_rate": len(completed) / max(len(matches), 1),
            "wall_clock_seconds": time.time() - started,
            "parameters_unchanged": True,
            "paired_deals": True,
            "paired_deal_guarantee": (
                "The current bridge deals from the same seed tape. "
                "Approved generator streams are not yet the deal source."
            ),
            "voting_outcomes": unavailable(
                "vote tallies are recorded only when public vote_result events are observed"
            )
            if all(item.get("vote_attempts", 0) == 0 for item in matches)
            else {
                "attempts": sum(int(item.get("vote_attempts") or 0) for item in matches),
                "results": sum(int(item.get("vote_results") or 0) for item in matches),
            },
            "by_difficulty": {
                str(profile.get("difficulty", 100)): {
                    "matches": len(matches),
                    "completed": len(completed),
                }
            },
            "by_opponent": {mode: {"matches": len(matches)}},
        }
    )
    if totals["declaration_attempts"] == 0:
        summary["declaration_accuracy"] = None
        summary["correct_declarations"] = 0
        summary["incorrect_declarations"] = 0
    else:
        measured_declarations = [
            item
            for item in matches
            if item.get("correct_declarations") is not None
            and item.get("incorrect_declarations") is not None
        ]
        if not measured_declarations:
            summary["declaration_accuracy"] = None
            summary["correct_declarations"] = None
            summary["incorrect_declarations"] = None
        else:
            correct = sum(int(item["correct_declarations"]) for item in measured_declarations)
            incorrect = sum(int(item["incorrect_declarations"]) for item in measured_declarations)
            summary["correct_declarations"] = correct
            summary["incorrect_declarations"] = incorrect
            summary["declaration_accuracy"] = (
                None if correct + incorrect == 0 else correct / (correct + incorrect)
            )
    if logger is not None:
        logger.emit("evaluation", evaluation_metrics(summary), step=0)
    payload = {"profile": profile, "matches": matches, "summary": summary}
    (destination / "evaluation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
