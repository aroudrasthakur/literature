from __future__ import annotations

import json
import random

import pytest
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.seats import SEAT_IDS, team_of
from literature_ai.data.training_view import (
    ego_action_to_engine,
    enumerate_ego_candidates,
    parse_actor_input,
)
from literature_ai.environments.bridge import EngineBridge
from literature_ai.environments.pettingzoo_env import LiteratureAECEnv
from literature_ai.training.returns import seat_decision_windows
from tests.training.rl_helpers import play


@pytest.fixture(scope="module")
def env():
    env = LiteratureAECEnv(max_transitions=1500)
    yield env
    env.close()


def random_game(env: LiteratureAECEnv, seed: int) -> dict:
    """Play random legal actions to the end and note what happened."""
    env.reset(seed=seed)
    rng = random.Random(seed)
    statuses = list(env.transitions)
    actions, times = [], []
    while env.agents:
        seat = env.agent_selection
        actor_input = parse_actor_input(env.actor_input(seat))
        candidates = enumerate_ego_candidates(actor_input["legalActions"])
        assert candidates, "a seat was selected that cannot act"
        action = ego_action_to_engine(seat, rng.choice(candidates).payload)
        times.append(env.state()["transitions"])
        env.step(action)
        statuses += env.transitions
        actions.append((seat, json.dumps(action, sort_keys=True)))
    return {"statuses": statuses, "actions": actions, "phases": {s["phaseKind"] for s in statuses}}


# Seeds 3, 7 and 8 stalled or crashed before. Seed 13 needs a stage to expire.
@pytest.mark.parametrize("seeds", [(3, 7), (8, 13)])
def test_games_run_to_the_end_through_every_phase(env, seeds) -> None:
    games = [random_game(env, seed) for seed in seeds]
    for game in games:
        last = game["statuses"][-1]
        assert last["finished"] and last["winningTeamId"] in {"A", "B"}
        assert last["scores"][last["winningTeamId"]] == 5
        assert [s["transitions"] for s in game["statuses"]] == list(
            range(1, len(game["statuses"]) + 1)
        )
        assert len(game["actions"]) + last["timeouts"] == last["transitions"]
        assert all(env.terminations.values()) and not any(env.truncations.values())
    if 13 in seeds:
        assert games[-1]["statuses"][-1]["timeouts"] > 0
    assert {"assignment", "endgame_vote"} <= set().union(*(game["phases"] for game in games))


def test_games_are_independent_and_reproducible(env) -> None:
    first = random_game(env, 10)
    random_game(env, 11)
    assert random_game(env, 10) == {
        **first,
        "statuses": [
            {**status, "gameId": env.state()["gameId"]} | {"deadline": status["deadline"]}
            for status in first["statuses"]
        ],
    }


def test_a_new_engine_process_plays_the_same_game(env) -> None:
    first = random_game(env, 10)
    other = LiteratureAECEnv(max_transitions=1500)
    try:
        second = random_game(other, 10)
    finally:
        other.close()
    assert second["actions"] == first["actions"]
    for left, right in zip(first["statuses"], second["statuses"], strict=True):
        assert {**left, "gameId": ""} == {**right, "gameId": ""}


def test_the_clock_and_the_seat_order_vary(env) -> None:
    env.reset(seed=2)
    remaining, first_seats = set(), set()
    for seed in range(6):
        env.reset(seed=seed)
        first_seats.add(env.agent_selection)
        remaining.add(env.actor_input(env.agent_selection)["remainingMs"])
    assert len(first_seats) > 1 and len(remaining) == 6
    assert all(0 < value < 30_000 for value in remaining)


def test_deals_are_not_biased() -> None:
    bridge = EngineBridge()
    games = 600
    counts = [[0] * 6 for _ in range(54)]
    try:
        for seed in range(games):
            bridge.reset(seed)
            for card, owner in enumerate(bridge.critic("A1")["trueOwners"]):
                counts[card][owner] += 1
    finally:
        bridge.close()
    expected = games / 6
    worst = max(sum((n - expected) ** 2 / expected for n in row) for row in counts)
    # The 1e-6 quantile for five degrees of freedom is 35.9. The old shuffle was over 100.
    assert worst < 36


def test_ratings_reach_the_memory_and_nothing_else(env) -> None:
    ratings = {seat: 0 if seat == "B1" else 100 for seat in SEAT_IDS}
    env.reset(seed=4)
    hands = env.critic_state("A1")["hands"]
    env.reset(seed=4, options={"ratings": ratings})
    assert env.critic_state("A1")["hands"] == hands
    rng = random.Random(4)
    for _ in range(40):
        seat = env.agent_selection
        candidates = enumerate_ego_candidates(env.actor_input(seat)["legalActions"])
        env.step(ego_action_to_engine(seat, rng.choice(candidates).payload))
    inputs = {seat: env.actor_input(seat) for seat in SEAT_IDS}
    assert {seat: value["difficulty"] for seat, value in inputs.items()} == ratings
    assert len(inputs["B1"]["history"]) < len(inputs["A1"]["history"])
    # Looking at one seat changes neither its own input nor that of another seat.
    assert inputs == {seat: env.actor_input(seat) for seat in reversed(SEAT_IDS)}
    with pytest.raises(ContractError, match="ratings"):
        env.bridge.reset(4, ratings=[100] * 5)


def test_a_selected_seat_must_act(env) -> None:
    env.reset(seed=1)
    before = env.state()
    with pytest.raises(ContractError, match="must act"):
        env.step(None)
    assert env.state() == before


def test_rewards_stay_aligned_when_a_stage_expires() -> None:
    env = LiteratureAECEnv(max_transitions=1500)
    step = env.bridge.step

    def nobody_can_act_once(seat, action):
        status = step(seat, action)
        return {**status, "eligibleSeats": []} if status["transitions"] == 2 else status

    env.bridge.step = nobody_can_act_once
    try:
        _policy, buffer, _config = play(env=env, decisions=5)
    finally:
        env.close()
    assert buffer.timeout_count == 1
    assert [record.transition_index for record in buffer.records] == [0, 1, 3, 4, 5]
    assert buffer.transition_count == 6
    for seat in SEAT_IDS:
        for _record, start, end in seat_decision_windows(buffer, seat):
            assert 0 <= start < end <= 6
    assert {team_of(record.seat_id) for record in buffer.records} <= {"A", "B"}
