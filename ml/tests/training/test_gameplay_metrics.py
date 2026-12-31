"""Evaluation figures on games that are short enough to count by hand."""

from __future__ import annotations

import json

import pytest
import torch
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.seats import SEAT_IDS
from literature_ai.training.evaluation import (
    evaluate_checkpoint,
    interval_over_deals,
    measure_gameplay_metrics,
)
from literature_ai.training.evaluation_runner import main as evaluation_main
from literature_ai.training.parallel import GameSpec, ParallelCollector
from literature_ai.training.rollout_buffer import RolloutBuffer
from tests.training.rl_helpers import small_policy


def _buffer(*steps: tuple) -> RolloutBuffer:
    """Steps are (seat, action, outcome of a request, public event)."""
    buffer = RolloutBuffer("hand-made")
    awards: list[dict] = []
    request = None
    for seat, action, outcome, event in steps:
        if outcome:
            request = {"requesterId": seat, "targetId": "B1", "cardId": "x", "outcome": outcome}
        declared = event.get("lastDeclaration") or event
        if "outcome" in declared:
            awards.append({"setId": len(awards) + 1, "winningTeamId": declared["winningTeamId"]})
        buffer.public_log.append(
            {
                "latestRequest": request,
                "awardedSets": list(awards),
                "currentPublicEvent": event,
                "last": {"seat": seat, "action": action},
            }
        )
        buffer.add_transition_rewards(dict.fromkeys(SEAT_IDS, 0.0))
    return buffer


TURN = {"kind": "turn_started"}


def _declared(declarer: str, outcome: str, final: bool = False) -> dict:
    other = "B" if declarer[0] == "A" else "A"
    result = {
        "declarerId": declarer,
        "outcome": outcome,
        "winningTeamId": declarer[0] if outcome == "correct" else other,
    }
    if final:
        return {"kind": "game_finished", "lastDeclaration": result}
    return {"kind": "declaration_result", **result}


def test_figures_match_a_game_counted_by_hand() -> None:
    game = _buffer(
        ("A1", "REQUEST_CARD", "success", TURN),
        # The same request again, after the turn came back, is a second request.
        ("A1", "REQUEST_CARD", "success", TURN),
        ("A1", "REQUEST_CARD", "failure", TURN),
        ("B1", "REQUEST_CARD", "failure", TURN),
        ("A1", "START_DECLARATION", None, {"kind": "selection_opened"}),
        # Nothing was requested here, although the last request is still shown.
        (None, "TIMER_EXPIRED", None, {"kind": "selection_cancelled", "declarerId": "A1"}),
        ("A1", "START_DECLARATION", None, {"kind": "selection_opened"}),
        ("A1", "SUBMIT_DECLARATION", None, _declared("A1", "correct")),
        ("A1", "START_DECLARATION", None, {"kind": "selection_opened"}),
        ("A1", "SUBMIT_DECLARATION", None, _declared("A1", "incorrect")),
        ("B1", "START_DECLARATION", None, {"kind": "selection_opened"}),
        (None, "TIMER_EXPIRED", None, _declared("B1", "assignment_timeout")),
        ("A3", "SUBMIT_DECLARATION", None, _declared("A3", "correct", final=True)),
    )
    ours, theirs = measure_gameplay_metrics(game, "A"), measure_gameplay_metrics(game, "B")
    assert ours["request_attempts"] == 3
    assert ours["request_success_rate"] == pytest.approx(2 / 3)
    assert ours["declaration_attempts"] == 3
    assert ours["cancelled_declarations"] == 1
    # The last one was made in the final stage, and it is not an attempt that was opened.
    assert ours["resolved_declarations"] == 3
    assert (ours["correct_declarations"], ours["incorrect_declarations"]) == (2, 1)
    assert ours["declaration_accuracy"] == pytest.approx(2 / 3)
    assert theirs["request_success_rate"] == 0.0
    assert (theirs["resolved_declarations"], theirs["timed_out_declarations"]) == (1, 1)
    assert theirs["declaration_accuracy"] == 0.0
    both = measure_gameplay_metrics(game)
    assert both["request_attempts"] == 4 and both["resolved_declarations"] == 4
    assert both["declaration_accuracy"] == 0.5


def test_a_figure_without_events_is_missing_and_not_zero() -> None:
    metrics = measure_gameplay_metrics(_buffer(("A1", "CAST_VOTE", None, TURN)), "A")
    assert metrics["request_success_rate"] is None
    assert metrics["declaration_accuracy"] is None
    assert metrics["vote_attempts"] == 1


def test_real_games_account_for_every_award_and_memory() -> None:
    policy, _agents = small_policy()
    ratings = {seat: 100 if seat[0] == "A" else 30 for seat in SEAT_IDS}
    scripts = {seat: "heuristic-balanced" for seat in SEAT_IDS}
    specs = [
        GameSpec(seed, f"g{seed}", ratings, scripts=scripts, learners=frozenset())
        for seed in range(6)
    ]
    collector = ParallelCollector(3, 1, 1500)
    try:
        from literature_ai.training.config import TrainingConfig

        games = collector.collect(
            specs, policy, TrainingConfig(max_decisions=9), "v", torch.device("cpu")
        )
    finally:
        collector.close()
    for game in games:
        a, b = (measure_gameplay_metrics(game, team) for team in "AB")
        assert game.terminated
        assert a["resolved_declarations"] + b["resolved_declarations"] == sum(
            game.final_scores.values()
        )
        # A team wins its own correct declarations and the failed ones of the other team.
        assert game.final_scores["A"] == a["correct_declarations"] + (
            b["resolved_declarations"] - b["correct_declarations"]
        )
        for seat in SEAT_IDS:
            assert 0 < game.retained_memory_sizes[seat]
            full = game.memory_retention[seat] == 1.0
            assert full if ratings[seat] == 100 else not full


def test_the_interval_uses_deals_and_not_games() -> None:
    # Two deals, each won once from both sides, vary as two observations and not four.
    assert interval_over_deals({1: [1.0, 0.0], 2: [0.0, 1.0]}) == {
        "mean": 0.5,
        "low": 0.5,
        "high": 0.5,
        "deals": 2,
    }
    spread = interval_over_deals({1: [1.0, 1.0], 2: [0.0, 0.0]})
    assert spread["low"] < 0 < 1 < spread["high"]
    assert interval_over_deals({1: [1.0]}) is None


PROFILE = {"seed": 11, "maxGames": 4, "maxDecisions": 2000, "maxTransitionsPerGame": 2000}


def test_a_heuristic_against_itself_is_even_on_paired_deals(tmp_path) -> None:
    profile = {
        **PROFILE,
        "mode": "vs_heuristic",
        "opponentPolicy": "heuristic-bold",
        "evaluatedPolicy": "heuristic-bold",
        "environments": 4,
    }
    result = evaluate_checkpoint(None, profile, tmp_path)
    summary = result["summary"]
    # Both sides of a deal are the same game here, so each side wins exactly one.
    assert summary["win_rate_by_deal"] == {"mean": 0.5, "low": 0.5, "high": 0.5, "deals": 4}
    assert summary["average_set_difference"] == 0.0
    assert summary["completed"] == 8 and summary["illegal_actions"] == 0
    assert summary["request_success_rate"] == summary["opponent"]["request_success_rate"]


def test_evaluation_repeats_and_does_not_depend_on_the_environments(tmp_path) -> None:
    def matches(environments: int, workers: int):
        profile = {**PROFILE, "maxGames": 2, "maxDecisions": 40, "mode": "vs_random"}
        profile |= {"environments": environments, "bridgeWorkers": workers}
        return evaluate_checkpoint(None, profile, tmp_path)["matches"]

    assert matches(1, 1) == matches(4, 2)


def test_the_command_covers_several_opponents(tmp_path) -> None:
    opponents = ["random-legal", "heuristic-cautious"]
    arguments = ["--reference", "heuristic-basic", "--games", "1", "--output", str(tmp_path)]
    assert evaluation_main([*arguments, "--opponents", *opponents]) == 0
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert [summary[name]["opponent_policy"] for name in opponents] == opponents


@pytest.mark.parametrize(
    "profile",
    [
        {"mode": "vs_heuristic", "opponentPolicy": "heuristic-unknown"},
        {"mode": "vs_historical"},
        {"mode": "vs_random", "evaluatedPolicy": "mine"},
        {"mode": "elsewhere"},
    ],
)
def test_unknown_evaluations_are_refused(profile, tmp_path) -> None:
    with pytest.raises(ContractError):
        evaluate_checkpoint(None, profile, tmp_path)
