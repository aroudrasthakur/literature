from __future__ import annotations

import numpy as np
from literature_ai.contracts.catalog import card_index
from literature_ai.contracts.events import ObservedEvent
from literature_ai.contracts.observation import parse_observation
from literature_ai.contracts.seats import seat_index
from literature_ai.reasoning.beliefs import reconstruct_beliefs
from literature_ai.reasoning.constraints import CONFIRMED, IMPOSSIBLE
from literature_ai.reasoning.deduction import deduce_constraints
from tests.helpers import make_observation


def test_failed_request_records_historical_exclusions_without_claiming_current_owner() -> None:
    observation = parse_observation(
        make_observation(own_hand=["S:2", "C:2", "H:2", "D:2", "S:9", "C:9", "H:9", "D:9", "S:10"])
    )
    event = ObservedEvent(
        event_id="r1",
        observed_revision=1,
        observation_index=0,
        event_type="request",
        card_id="S:3",
        set_id=1,
        requester_id="B1",
        target_id="A3",
        actor_id="B1",
        request_succeeded=False,
        observed_turn_id="t1",
    )
    constraints = deduce_constraints(observation, [event], forgotten_request=False)
    failed = [item for item in constraints.relational if item["kind"] == "failed_request"]
    assert failed
    assert failed[0]["requesterLackedCard"] is True
    card = card_index("S:3")
    assert constraints.matrix[card, seat_index("A1")] == IMPOSSIBLE
    assert CONFIRMED not in constraints.matrix[card]


def test_successful_transfer_establishes_current_owner_only_with_complete_history() -> None:
    observation = parse_observation(
        make_observation(own_hand=["S:2", "C:2", "H:2", "D:2", "S:9", "C:9", "H:9", "D:9", "S:10"])
    )
    event = ObservedEvent(
        event_id="r1",
        observed_revision=1,
        observation_index=0,
        event_type="request",
        card_id="S:3",
        set_id=1,
        requester_id="B1",
        target_id="A2",
        actor_id="B1",
        request_succeeded=True,
        observed_turn_id="t1",
    )
    complete = deduce_constraints(observation, [event], forgotten_request=False)
    incomplete = deduce_constraints(observation, [event], forgotten_request=True)
    card = card_index("S:3")
    assert complete.matrix[card, seat_index("B1")] == CONFIRMED
    assert incomplete.matrix[card, seat_index("B1")] != CONFIRMED


def test_forgotten_later_transfer_removes_current_ownership_claim() -> None:
    observation = parse_observation(
        make_observation(own_hand=["S:2", "C:2", "H:2", "D:2", "S:9", "C:9", "H:9", "D:9", "S:10"])
    )
    first = ObservedEvent(
        event_id="r1",
        observed_revision=1,
        observation_index=0,
        event_type="request",
        card_id="S:3",
        set_id=1,
        requester_id="B1",
        target_id="A2",
        actor_id="B1",
        request_succeeded=True,
        observed_turn_id="t1",
    )
    remaining = deduce_constraints(observation, [first], forgotten_request=True)
    assert remaining.matrix[card_index("S:3"), seat_index("B1")] != CONFIRMED


def test_beliefs_normalize_and_mask_impossible_owners() -> None:
    observation = parse_observation(
        make_observation(own_hand=["S:2", "C:2", "H:2", "D:2", "S:9", "C:9", "H:9", "D:9", "S:10"])
    )
    constraints = deduce_constraints(observation, [], forgotten_request=False)
    beliefs = reconstruct_beliefs(observation, constraints, logits=np.zeros((54, 6)))
    own = card_index("S:2")
    assert beliefs.ownership[own, seat_index("A1")] == 1.0
    other = card_index("S:3")
    assert beliefs.ownership[other, seat_index("A1")] == 0.0
    assert np.isclose(beliefs.ownership[other].sum(), 1.0)
    beliefs.validate()


def test_resolved_cards_are_excluded_from_active_ownership() -> None:
    observation = parse_observation(
        make_observation(
            own_hand=["C:2", "H:2", "D:2", "S:9", "C:9", "H:9", "D:9", "S:10"],
            awarded=[{"setId": 1, "winningTeamId": "A"}],
            counts={"A1": 8, "B1": 8, "A2": 8, "B2": 8, "A3": 8, "B3": 8},
        )
    )
    constraints = deduce_constraints(observation, [], forgotten_request=False)
    beliefs = reconstruct_beliefs(observation, constraints)
    assert beliefs.resolved_mask[card_index("S:2")]
    assert np.allclose(beliefs.ownership[card_index("S:2")], 0.0)


def test_unknown_joint_confidence_is_explicit_when_unproven() -> None:
    observation = parse_observation(make_observation())
    constraints = deduce_constraints(observation, [], forgotten_request=False)
    beliefs = reconstruct_beliefs(observation, constraints, sample_seed=1)
    assert beliefs.set_beliefs.shape == (9, 3)
    assert beliefs.set_available.dtype == bool
