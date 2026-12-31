from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.seats import SEAT_IDS, team_of
from literature_ai.data.dataset import InMemorySupervisedDataset
from literature_ai.models.config import ModelConfig
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training.checkpoints import (
    check_actor_ownership_semantics,
    load_training_checkpoint,
)
from literature_ai.training.config import TrainingConfig
from literature_ai.training.controllers import PolicyCache
from literature_ai.training.metrics import ExperimentLogger
from literature_ai.training.parallel import CollectionStats, GameSpec, ParallelCollector
from literature_ai.training.population import HEURISTIC_POLICIES, RANDOM_POLICY, OpponentSpec
from literature_ai.training.rollout_buffer import RolloutBuffer
from literature_ai.training.self_play import build_seat_agents, match_controllers
from literature_ai.training.supervised import evaluate_supervised

EVALUATION_SEED_OFFSET = 1_000_000
SUPPORTED_MODES = ("vs_random", "vs_historical", "vs_heuristic", "mixed")
DECLARATION_COUNTS = {
    "correct": "correct_declarations",
    "incorrect": "incorrect_declarations",
    "assignment_timeout": "timed_out_declarations",
}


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
    return str(profile.get("mode") or "vs_random")


def opponent_policy(profile: dict[str, Any], mode: str) -> str:
    """The generator policy that plays the other seats."""
    if mode in ("vs_random", "mixed"):
        return RANDOM_POLICY
    policy = str(profile.get("opponentPolicy") or "heuristic-balanced")
    if policy not in HEURISTIC_POLICIES:
        raise ContractError(f"unknown heuristic opponent: {policy}")
    return policy


def mode_assignment(
    mode: str,
    swap: bool,
    historical: str | None,
    rotation: int = 0,
    heuristic: str = "heuristic-balanced",
) -> dict[str, OpponentSpec]:
    if mode not in SUPPORTED_MODES:
        raise ContractError(f"unsupported evaluation mode: {mode}")
    if mode == "vs_historical" and not historical:
        raise ContractError("historical evaluation requires a historical checkpoint")
    evaluated_team = "B" if swap else "A"
    rotated = SEAT_IDS[rotation % len(SEAT_IDS) :] + SEAT_IDS[: rotation % len(SEAT_IDS)]
    current = {
        seat
        for seat in SEAT_IDS
        if (seat in rotated[:2] if mode == "mixed" else team_of(seat) == evaluated_team)
    }

    def spec(seat: str) -> OpponentSpec:
        if seat in current:
            return OpponentSpec("current", "current")
        if mode == "vs_historical":
            return OpponentSpec("historical", "checkpoint", checkpoint=historical)
        if mode == "vs_heuristic":
            return OpponentSpec(heuristic, "heuristic", policy=heuristic)
        return OpponentSpec(RANDOM_POLICY, "random")

    return {seat: spec(seat) for seat in SEAT_IDS}


def _rate(part: int, whole: int) -> float | None:
    return part / whole if whole else None


COUNTS = (
    "request_attempts",
    "successful_requests",
    "failed_requests",
    "declaration_attempts",
    "cancelled_declarations",
    "resolved_declarations",
    "correct_declarations",
    "incorrect_declarations",
    "timed_out_declarations",
    "vote_attempts",
)


def _with_rates(counts: dict[str, int]) -> dict[str, Any]:
    return {
        **counts,
        "request_success_rate": _rate(counts["successful_requests"], counts["request_attempts"]),
        "declaration_accuracy": _rate(
            counts["correct_declarations"], counts["resolved_declarations"]
        ),
    }


def measure_gameplay_metrics(buffer: RolloutBuffer, team: str | None = None) -> dict[str, Any]:
    """What the seats of one team did in a game, or all seats without a team.

    - A request counts when the engine accepted it. Its success rate is the share
      of requests that obtained the card.
    - A declaration attempt is an accepted `START_DECLARATION`. It can be cancelled
      by its selection timer, and then no set is at stake.
    - A declaration is resolved when its set is awarded. In the final stage a seat
      declares without a `START_DECLARATION`, so there can be more of these than
      attempts. Accuracy is the share of resolved declarations with the outcome
      `correct`. Wrong assignments and assignment timeouts both count against it.
    """
    counts = dict.fromkeys(COUNTS, 0)
    vote_results = awards = 0

    def counted(seat: object) -> bool:
        return isinstance(seat, str) and (team is None or team_of(seat) == team)

    for snapshot in buffer.public_log:
        event = snapshot.get("currentPublicEvent") or {}
        last = snapshot.get("last") or {}
        if counted(last.get("seat")):
            if last["action"] == "REQUEST_CARD":
                counts["request_attempts"] += 1
                succeeded = snapshot["latestRequest"]["outcome"] == "success"
                counts["successful_requests" if succeeded else "failed_requests"] += 1
            elif last["action"] == "START_DECLARATION":
                counts["declaration_attempts"] += 1
            elif last["action"] == "CAST_VOTE":
                counts["vote_attempts"] += 1
        if event.get("kind") == "selection_cancelled" and counted(event.get("declarerId")):
            counts["cancelled_declarations"] += 1
        vote_results += event.get("kind") == "vote_result"
        if len(snapshot.get("awardedSets") or []) == awards:
            continue
        awards += 1
        # The declaration that ends the game is reported as part of the ending.
        final = event.get("kind") == "game_finished"
        declaration = event.get("lastDeclaration") if final else event
        if not declaration or "outcome" not in declaration:
            raise ContractError("a set was awarded without a public declaration")
        if counted(declaration["declarerId"]):
            counts["resolved_declarations"] += 1
            counts[DECLARATION_COUNTS[declaration["outcome"]]] += 1
    decisions = sum(team is None or team_of(record.seat_id) == team for record in buffer.records)
    return {
        **_with_rates(counts),
        "vote_results": vote_results,
        "illegal_actions": buffer.illegal_action_count,
        "illegal_action_rate": _rate(buffer.illegal_action_count, decisions),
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
            "average_retained_events average_memory_retention illegal_action_rate "
            "timeout_frequency inference_latency_seconds wall_clock_seconds"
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


def interval_over_deals(values: dict[Any, list[float]], z: float = 1.96) -> dict[str, Any] | None:
    """Mean and 95% interval, with a deal as the unit.

    Both sides of a deal are played, and those two games are not independent.
    """
    means = [sum(items) / len(items) for items in values.values()]
    if len(means) < 2:
        return None
    error = z * statistics.stdev(means) / math.sqrt(len(means))
    center = statistics.fmean(means)
    return {"mean": center, "low": center - error, "high": center + error, "deals": len(means)}


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _specs(
    profile: dict[str, Any],
    mode: str,
    seeds: list[int],
    policy: TrainablePolicy,
    cache: PolicyCache,
    device: torch.device,
) -> list[tuple[GameSpec, dict[str, Any]]]:
    """Every game, with what the report says about it."""
    reference = profile.get("evaluatedPolicy")
    rating = int(profile.get("difficulty", 100))
    other = int(profile.get("opponentDifficulty", rating))
    both_sides = bool(profile.get("swapTeams", True)) and mode != "mixed"
    both_seatings = bool(profile.get("seatRotation", True)) and mode == "mixed"
    games = []
    for index, match_seed in enumerate(seeds):
        for swap in (False, True) if both_sides else (False,):
            for rotation in (0, 1) if both_seatings else (index,):
                assignment = mode_assignment(
                    mode,
                    swap,
                    profile.get("historicalCheckpoint"),
                    rotation,
                    opponent_policy(profile, mode),
                )
                ratings = {
                    seat: rating if spec.kind == "current" else other
                    for seat, spec in assignment.items()
                }
                controllers, scripts = match_controllers(assignment, ratings, policy, cache, device)
                for seat, spec in assignment.items():
                    if spec.kind == "current":
                        # The collector plays seats without a controller with the policy.
                        del controllers[seat]
                        if reference:
                            scripts[seat] = str(reference)
                deal = EVALUATION_SEED_OFFSET + match_seed
                spec = GameSpec(
                    seed=deal,
                    game_id=f"evaluation-{len(games)}",
                    ratings=ratings,
                    controllers=controllers,
                    scripts=scripts,
                    # Nothing is trained, so no decision needs a value.
                    learners=frozenset(),
                    rngs={
                        seat: random.Random(deal * 17 + number)
                        for number, seat in enumerate(SEAT_IDS)
                    },
                )
                evaluated = "mixed" if mode == "mixed" else ("B" if swap else "A")
                about = {
                    "evaluated_team": evaluated,
                    "seed": match_seed,
                    "evaluation_seed": deal,
                    "swap": swap,
                    "rotation": rotation,
                    "mode": mode,
                    "difficulties": ratings,
                    "team_composition": {seat: item.kind for seat, item in assignment.items()},
                }
                games.append((spec, about))
    return games


def _match(buffer: RolloutBuffer, about: dict[str, Any]) -> dict[str, Any]:
    team = about["evaluated_team"]
    other = {"A": "B", "B": "A"}.get(team)
    match = {
        **about,
        "status": "completed" if buffer.terminated else "truncated",
        "winner": buffer.winning_team_id if buffer.terminated else None,
        "scores": dict(buffer.final_scores),
        "sets_won": buffer.final_scores.get(team),
        "sets_lost": None if other is None else buffer.final_scores[other],
        "boundary": buffer.boundary_reason,
        "retained_memory_sizes": dict(buffer.retained_memory_sizes),
        "memory_retention": dict(buffer.memory_retention),
        **measure_gameplay_metrics(buffer, None if other is None else team),
    }
    if other is not None:
        match["opponent"] = measure_gameplay_metrics(buffer, other)
    return match


def _totals(items: list[dict[str, Any]]) -> dict[str, Any]:
    return _with_rates({name: sum(item[name] for item in items) for name in COUNTS})


def _summarize(mode: str, matches: list[dict[str, Any]], stats: CollectionStats) -> dict[str, Any]:
    if mode == "mixed":
        summary = {
            **summarize_match_outcomes(matches),
            "games_won": None,
            "games_lost": None,
            "evaluated_win_rate": None,
            "evaluated_win_rate_ci": None,
            "note": "Mixed-team results are not standalone model-versus-opponent win rates.",
        }
    else:
        summary = summarize_match_outcomes(matches)
    completed = [match for match in matches if match["status"] == "completed"]
    if mode != "mixed":
        wins: dict[int, list[float]] = {}
        margins: dict[int, list[float]] = {}
        for match in completed:
            won = float(match["winner"] == match["evaluated_team"])
            wins.setdefault(match["seed"], []).append(won)
            margin = match["sets_won"] - match["sets_lost"]
            margins.setdefault(match["seed"], []).append(margin)
        summary["win_rate_by_deal"] = interval_over_deals(wins)
        summary["set_difference_by_deal"] = interval_over_deals(margins)
        summary["average_sets_won"] = _mean([match["sets_won"] for match in completed])
        summary["average_sets_lost"] = _mean([match["sets_lost"] for match in completed])
        summary["average_set_difference"] = _mean(
            [match["sets_won"] - match["sets_lost"] for match in completed]
        )
        summary["opponent"] = _totals([match["opponent"] for match in matches])

    def evaluated_seats(match: dict[str, Any], values: str) -> list[float]:
        return [
            value
            for seat, value in match[values].items()
            if match["team_composition"][seat] == "current"
        ]

    decisions = sum(match["decisions"] for match in matches)
    illegal = sum(match["illegal_actions"] for match in matches)
    timeouts = sum(match["timeouts"] for match in matches)
    lengths = [match["transitions"] for match in completed]
    return {
        **summary,
        "mode": mode,
        **_totals(matches),
        "correct_declarations_per_game": _rate(
            sum(match["correct_declarations"] for match in matches), len(matches)
        ),
        "vote_results": sum(match["vote_results"] for match in matches),
        "illegal_actions": illegal,
        "illegal_action_rate": _rate(illegal, decisions),
        "timeouts": timeouts,
        "timeout_frequency": _rate(timeouts, len(matches)),
        "average_completed_game_length": _mean(lengths),
        "longest_completed_game": max(lengths, default=None),
        "average_decisions": _rate(decisions, len(matches)),
        "average_retained_events": _mean(
            [n for match in matches for n in evaluated_seats(match, "retained_memory_sizes")]
        ),
        "average_memory_retention": _mean(
            [n for match in matches for n in evaluated_seats(match, "memory_retention")]
        ),
        "inference_latency_seconds": stats.inference_seconds / max(stats.decisions, 1),
        "average_inference_batch": stats.mean_batch,
    }


def evaluate_checkpoint(
    checkpoint: str | None,
    profile: dict[str, Any],
    output_dir: str | Path,
    logger: ExperimentLogger | None = None,
) -> dict[str, Any]:
    """Play the games of a profile. The policy samples its actions, as it does in training.

    With `evaluatedPolicy` a generator policy takes the place of the checkpoint, to
    give a reference on the same deals.
    """
    started = time.time()
    mode = resolve_evaluation_mode(profile)
    if mode not in SUPPORTED_MODES:
        raise ContractError(f"unsupported evaluation mode: {mode}")
    reference = profile.get("evaluatedPolicy")
    if reference and (checkpoint or reference not in (RANDOM_POLICY, *HEURISTIC_POLICIES)):
        raise ContractError("evaluatedPolicy must be a generator policy and needs no checkpoint")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    seed = int(profile.get("seed", 11))
    environments = int(profile.get("environments", 1))
    config = TrainingConfig.from_dict(
        {
            "stage": "mappo",
            "device": str(profile.get("device", "cpu")),
            "seed": seed,
            "maxDecisions": int(profile.get("maxDecisions", 8)),
            "maxTransitionsPerGame": int(profile.get("maxTransitionsPerGame", 16)),
            "maxGames": int(profile.get("maxGames", 1)),
            "rewardConfig": str(profile.get("rewardConfig", "r1")),
        }
    )
    device = torch.device(config.device)
    policy, _agents, model_config = load_evaluation_policy(checkpoint, seed)
    policy.to(device).set_eval_mode()
    before = _parameter_digest(policy)
    seeds = [int(item) for item in profile.get("seeds") or range(seed, seed + config.max_games)]
    games = _specs(profile, mode, seeds, policy, PolicyCache(1), device)
    collector = ParallelCollector(
        environments, int(profile.get("bridgeWorkers", 1)), config.max_transitions_per_game
    )
    try:
        buffers = collector.collect(
            [spec for spec, _about in games], policy, config, "evaluation", device
        )
        stats = collector.stats
    finally:
        collector.close()
    if buffers is None:
        raise ContractError("evaluation stopped before its games were complete")
    if before != _parameter_digest(policy):
        raise ContractError("evaluation updated policy parameters")
    matches = [_match(buffer, about) for buffer, (_spec, about) in zip(buffers, games, strict=True)]
    # Both sides of a deal start from the same hands, because the seed alone decides them.
    summary = {
        **_summarize(mode, matches, stats),
        "evaluated": reference or ("untrained" if checkpoint is None else Path(checkpoint).name),
        "opponent_policy": Path(str(profile["historicalCheckpoint"])).name
        if mode == "vs_historical"
        else opponent_policy(profile, mode),
        "checkpoint_sha256": None
        if checkpoint is None
        else hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        "checkpoint_architecture": None if reference else model_config.to_dict(),
        "games_per_deal": len(games) // len(seeds),
        "parameters_unchanged": True,
        "wall_clock_seconds": time.time() - started,
    }
    if logger is not None:
        logger.emit("evaluation", evaluation_metrics(summary), step=0)
    payload = {"profile": profile, "matches": matches, "summary": summary}
    (destination / "evaluation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
