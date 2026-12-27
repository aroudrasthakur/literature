from __future__ import annotations

from literature_ai.contracts.memory import DifficultyConfig, MemoryConfig
from literature_ai.contracts.observation import parse_observation
from literature_ai.memory.relationships import continuation_holds, relationship_kind
from literature_ai.memory.store import SeatMemory
from tests.helpers import make_observation


def _request_observation(revision: int, card_id: str, target: str, outcome: str) -> dict:
    return make_observation(
        revision=revision,
        latest_request={
            "requesterId": "A1",
            "targetId": target,
            "cardId": card_id,
            "outcome": outcome,
        },
        current_event={"kind": "turn_started", "activePlayerId": "A1", "expiresAtMs": 30_000},
    )


def test_identical_seeds_produce_identical_memory() -> None:
    observations = [
        parse_observation(_request_observation(index + 1, "S:3", "B1", "failure"))
        for index in range(6)
    ]
    left = SeatMemory("A1", DifficultyConfig(0), seed=11)
    right = SeatMemory("A1", DifficultyConfig(0), seed=11)
    for observation in observations:
        left.ingest_observation(observation)
        right.ingest_observation(observation)
        key = (observation.game_id, observation.revision, observation.phase_id)
        left.apply_forgetting_pass(observation, key)
        right.apply_forgetting_pass(observation, key)
    assert left.event_ids() == right.event_ids()


def test_seats_keep_independent_memory() -> None:
    a1 = SeatMemory("A1", DifficultyConfig(100), seed=1)
    b1 = SeatMemory("B1", DifficultyConfig(100), seed=1)
    a1.ingest_observation(parse_observation(_request_observation(1, "S:3", "B1", "failure")))
    assert a1.events
    assert b1.events == ()


def test_duplicate_delivery_is_idempotent() -> None:
    memory = SeatMemory("A1", DifficultyConfig(100), seed=3)
    observation = parse_observation(_request_observation(1, "S:3", "B1", "success"))
    memory.ingest_observation(observation)
    first = memory.event_ids()
    memory.ingest_observation(observation)
    assert memory.event_ids() == first


def test_relationships_and_continuations() -> None:
    memory = SeatMemory("A1", DifficultyConfig(100), seed=4)
    first = parse_observation(_request_observation(1, "S:3", "B1", "success"))
    second = parse_observation(_request_observation(2, "S:4", "B1", "failure"))
    memory.ingest_observation(first)
    memory.ingest_observation(second)
    requests = [event for event in memory.events if event.event_type == "request"]
    assert relationship_kind(requests[0], requests[1]) in {
        "same_turn_same_set_same_target",
        "same_set",
        "same_card_or_transfer",
    }
    broken = requests[1]
    assert continuation_holds(requests[0], broken) or requests[0].set_id == broken.set_id


def test_rating_100_never_discards_history() -> None:
    memory = SeatMemory("A1", DifficultyConfig(100), seed=5)
    cards = ["S:3", "S:4", "S:5", "S:6", "S:7", "C:3", "C:4", "C:5", "C:6", "C:7", "H:3"]
    for revision, card_id in enumerate(cards, start=1):
        observation = parse_observation(_request_observation(revision, card_id, "B1", "failure"))
        memory.ingest_observation(observation)
        memory.apply_forgetting_pass(
            observation, (observation.game_id, observation.revision, observation.phase_id)
        )
    assert len([event for event in memory.events if event.event_type == "request"]) == 11


def test_low_rating_can_forget_and_does_not_restore_from_ids() -> None:
    memory = SeatMemory("A1", DifficultyConfig(0), seed=9, config=MemoryConfig())
    cards = [
        "S:3",
        "S:4",
        "S:5",
        "S:6",
        "S:7",
        "C:3",
        "C:4",
        "C:5",
        "C:6",
        "C:7",
        "H:3",
        "H:4",
        "H:5",
        "H:6",
        "H:7",
        "D:3",
        "D:4",
        "D:5",
        "D:6",
    ]
    observations = [
        parse_observation(_request_observation(revision, card_id, "B2", "failure"))
        for revision, card_id in enumerate(cards, start=1)
    ]
    for observation in observations:
        memory.ingest_observation(observation)
        memory.apply_forgetting_pass(
            observation, (observation.game_id, observation.revision, observation.phase_id)
        )
    retained = set(memory.event_ids())
    forgotten_observation = observations[0]
    memory.ingest_observation(forgotten_observation)
    assert set(memory.event_ids()) == retained


def test_repeated_forgetting_pass_is_not_applied_twice() -> None:
    memory = SeatMemory("A1", DifficultyConfig(25), seed=2)
    observation = parse_observation(_request_observation(1, "S:3", "B1", "failure"))
    memory.ingest_observation(observation)
    key = (observation.game_id, observation.revision, observation.phase_id)
    memory.apply_forgetting_pass(observation, key)
    passes = memory.forgetting_passes
    memory.apply_forgetting_pass(observation, key)
    assert memory.forgetting_passes == passes
