from __future__ import annotations

import numpy as np
from literature_ai.contracts.events import ObservedEvent
from literature_ai.contracts.memory import DifficultyConfig, MemoryConfig
from literature_ai.contracts.observation import parse_observation
from literature_ai.memory.importance import compute_importance
from literature_ai.memory.relationships import continuation_holds, relationship_kind
from literature_ai.memory.saturation import saturation_multipliers
from literature_ai.memory.store import SeatMemory
from tests.helpers import make_observation


def _obs(revision: int, card_id: str, requester: str, target: str, outcome: str) -> dict:
    return make_observation(
        revision=revision,
        latest_request={
            "requesterId": requester,
            "targetId": target,
            "cardId": card_id,
            "outcome": outcome,
        },
        current_event={"kind": "turn_started", "activePlayerId": requester, "expiresAtMs": 30_000},
    )


def test_capacity_boundary_evicts_lowest_importance() -> None:
    memory = SeatMemory("A1", DifficultyConfig(0), seed=21, config=MemoryConfig())
    cards = ["S:3", "S:4", "S:5", "S:6", "S:7", "C:3", "C:4", "C:5", "C:6", "C:7"]
    for revision, card_id in enumerate(cards, start=1):
        observation = parse_observation(_obs(revision, card_id, "B1", "A2", "failure"))
        memory.ingest_observation(observation)
        memory.apply_forgetting_pass(
            observation, (observation.game_id, observation.revision, observation.phase_id)
        )
    assert len(memory.events) <= 8


def test_related_events_receive_higher_reinforcement() -> None:
    related = SeatMemory("A1", DifficultyConfig(100), seed=1)
    isolated = SeatMemory("A1", DifficultyConfig(100), seed=1)
    related.ingest_observation(parse_observation(_obs(1, "S:3", "A1", "B1", "success")))
    related.ingest_observation(parse_observation(_obs(2, "S:4", "A1", "B1", "success")))
    isolated.ingest_observation(parse_observation(_obs(1, "S:3", "A1", "B1", "success")))
    isolated.ingest_observation(parse_observation(_obs(2, "H:3", "B2", "A3", "failure")))
    related_obs = parse_observation(_obs(2, "S:4", "A1", "B1", "success"))
    isolated_obs = parse_observation(_obs(2, "H:3", "B2", "A3", "failure"))
    related_scores = compute_importance(list(related.events), related_obs, 4, 3.0)
    isolated_scores = compute_importance(list(isolated.events), isolated_obs, 4, 3.0)
    related_request = next(event for event in related.events if event.card_id == "S:3")
    isolated_request = next(event for event in isolated.events if event.card_id == "S:3")
    assert related_scores[related_request.event_id] >= isolated_scores[isolated_request.event_id]


def test_continuation_breaks_after_failed_request() -> None:
    memory = SeatMemory("A1", DifficultyConfig(100), seed=2)
    memory.ingest_observation(parse_observation(_obs(1, "S:3", "A1", "B1", "success")))
    memory.ingest_observation(parse_observation(_obs(2, "S:4", "A1", "B1", "failure")))
    memory.ingest_observation(parse_observation(_obs(3, "S:5", "B1", "A2", "success")))
    requests = [event for event in memory.events if event.event_type == "request"]
    assert continuation_holds(requests[0], requests[2], requests, True) is False


def test_successful_same_turn_requests_continue() -> None:
    memory = SeatMemory("A1", DifficultyConfig(100), seed=2)
    memory.ingest_observation(parse_observation(_obs(1, "S:3", "A1", "B1", "success")))
    memory.ingest_observation(
        parse_observation(
            make_observation(
                revision=2,
                latest_request={
                    "requesterId": "A1",
                    "targetId": "B2",
                    "cardId": "S:4",
                    "outcome": "success",
                },
                current_event={"kind": "turn_started", "activePlayerId": "A1", "expiresAtMs": 1},
            )
        )
    )
    requests = [event for event in memory.events if event.event_type == "request"]
    assert requests[0].observed_turn_id == requests[1].observed_turn_id
    assert continuation_holds(requests[0], requests[1], requests, True)


def test_indexes_are_rebuilt_from_surviving_events() -> None:
    memory = SeatMemory("A1", DifficultyConfig(100), seed=3)
    memory.ingest_observation(parse_observation(_obs(1, "S:3", "B1", "A2", "failure")))
    assert memory.events_for_card("S:3")
    assert memory.events_for_set(1)
    assert memory.events_for_player("B1")
    memory.reset()
    assert memory.events_for_card("S:3") == ()


def test_unknown_saturation_does_not_increase_forgetting() -> None:
    beliefs = np.zeros((9, 3))
    available = np.zeros(9, dtype=bool)
    multipliers = saturation_multipliers(beliefs, available, MemoryConfig(), 0)
    assert all(value == 1.0 for value in multipliers.values())
    enabled = MemoryConfig(saturation_enabled=True)
    still_unknown = saturation_multipliers(beliefs, available, enabled, 0)
    assert all(value == 1.0 for value in still_unknown.values())


def test_same_card_relationship_is_detected() -> None:
    left = ObservedEvent(
        event_id="a",
        observed_revision=1,
        observation_index=0,
        event_type="request",
        card_id="S:3",
        set_id=1,
        requester_id="B1",
        target_id="A2",
        actor_id="B1",
        request_succeeded=False,
        observed_turn_id="t1",
    )
    right = ObservedEvent(
        event_id="b",
        observed_revision=2,
        observation_index=1,
        event_type="request",
        card_id="S:3",
        set_id=1,
        requester_id="B2",
        target_id="A3",
        actor_id="B2",
        request_succeeded=True,
        observed_turn_id="t2",
    )
    assert relationship_kind(left, right) == "same_card_or_transfer"
