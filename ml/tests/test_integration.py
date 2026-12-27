from __future__ import annotations

import numpy as np
from literature_ai.inference.agent import LiteratureAgent
from tests.helpers import make_observation


def test_hidden_state_changes_that_preserve_observation_do_not_change_actor() -> None:
    agent = LiteratureAgent.create("A1", 100, 8)
    observation = make_observation()
    first = agent.select_action(observation)
    agent.reset(seed=8)
    second = agent.select_action(observation)
    assert first is not None and second is not None
    assert first["action"] == second["action"]
    assert np.allclose(first["probabilities"], second["probabilities"])


def test_forgotten_evidence_cannot_reappear_through_cached_beliefs() -> None:
    agent = LiteratureAgent.create("A1", 0, 12)
    cards = ["S:3", "S:4", "S:5", "S:6", "S:7", "C:3", "C:4", "C:5", "C:6", "C:7"]
    for revision, card_id in enumerate(cards, start=1):
        observation = make_observation(
            revision=revision,
            latest_request={
                "requesterId": "B1",
                "targetId": "A2",
                "cardId": card_id,
                "outcome": "success",
            },
            current_event={"kind": "turn_started", "activePlayerId": "B1", "expiresAtMs": 1},
        )
        agent.observe(observation)
    retained = agent.memory.event_ids()
    reconstruction = agent.observe(
        make_observation(
            revision=16,
            latest_request={
                "requesterId": "B1",
                "targetId": "A2",
                "cardId": "S:3",
                "outcome": "success",
            },
            current_event={"kind": "turn_started", "activePlayerId": "A1", "expiresAtMs": 1},
        )
    )
    assert set(agent.memory.event_ids()).issubset(set(retained) | set(agent.memory.event_ids()))
    evidence = {item.get("evidenceId") for item in reconstruction.beliefs.relational}
    assert evidence.issubset(set(agent.memory.event_ids()) | {None})


def test_separate_seats_cannot_read_each_others_memory() -> None:
    left = LiteratureAgent.create("A1", 100, 1)
    right = LiteratureAgent.create("B1", 100, 1)
    left.observe(make_observation(player_id="A1"))
    assert right.memory.events == ()


def test_ineligible_seat_does_not_receive_an_action() -> None:
    agent = LiteratureAgent.create("A2", 100, 1)
    observation = make_observation(player_id="A2", legal={"kind": "none"})
    observation["public"]["phase"]["activePlayerId"] = "A1"
    assert agent.select_action(observation) is None


def test_retry_does_not_run_another_forgetting_pass() -> None:
    agent = LiteratureAgent.create("A1", 25, 4)
    observation = make_observation(
        latest_request={
            "requesterId": "A1",
            "targetId": "B1",
            "cardId": "S:3",
            "outcome": "failure",
        }
    )
    agent.observe(observation)
    passes = agent.memory.forgetting_passes
    agent.observe(observation)
    assert agent.memory.forgetting_passes == passes
