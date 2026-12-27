from __future__ import annotations

import numpy as np
from literature_ai.contracts.catalog import card_index, cards_in_set
from literature_ai.contracts.events import ObservedEvent
from literature_ai.contracts.observation import parse_observation
from literature_ai.contracts.seats import seat_index
from literature_ai.reasoning.beliefs import reconstruct_beliefs
from literature_ai.reasoning.constraints import CONFIRMED, IMPOSSIBLE
from literature_ai.reasoning.deduction import deduce_constraints
from literature_ai.reasoning.joint import OWN_TEAM
from tests.helpers import make_observation


def _hand() -> list[str]:
    return ["S:2", "C:2", "H:2", "D:2", "S:9", "C:9", "H:9", "D:9", "S:10"]


def _request(
    event_id: str,
    index: int,
    card_id: str,
    requester: str,
    target: str,
    success: bool,
) -> ObservedEvent:
    return ObservedEvent(
        event_id=event_id,
        observed_revision=index + 1,
        observation_index=index,
        event_type="request",
        card_id=card_id,
        set_id=1 if card_id.startswith("S:") and card_id[2] in "234567" else 2,
        requester_id=requester,
        target_id=target,
        actor_id=requester,
        request_succeeded=success,
        observed_turn_id="t1",
    )


def test_failed_request_excludes_requester_and_target_when_history_complete() -> None:
    observation = parse_observation(make_observation(own_hand=_hand()))
    event = _request("r1", 0, "S:3", "B1", "A3", False)
    event = ObservedEvent(**{**event.__dict__, "set_id": 1})
    constraints = deduce_constraints(observation, [event], forgotten_request=False)
    card = card_index("S:3")
    assert constraints.matrix[card, seat_index("B1")] == IMPOSSIBLE
    assert constraints.matrix[card, seat_index("A3")] == IMPOSSIBLE
    possession = [item for item in constraints.relational if item["kind"] == "same_set_possession"]
    assert possession
    assert possession[0]["player"] == "B1"


def test_forgotten_history_does_not_apply_failed_request_as_current_proof() -> None:
    observation = parse_observation(make_observation(own_hand=_hand()))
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
    constraints = deduce_constraints(observation, [event], forgotten_request=True)
    card = card_index("S:3")
    assert constraints.matrix[card, seat_index("B1")] != CONFIRMED
    assert constraints.matrix[card, seat_index("B1")] != IMPOSSIBLE


def test_multiple_transfers_follow_latest_complete_history() -> None:
    observation = parse_observation(make_observation(own_hand=_hand()))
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
    second = ObservedEvent(
        event_id="r2",
        observed_revision=2,
        observation_index=1,
        event_type="request",
        card_id="S:3",
        set_id=1,
        requester_id="B2",
        target_id="B1",
        actor_id="B2",
        request_succeeded=True,
        observed_turn_id="t2",
    )
    constraints = deduce_constraints(observation, [first, second], forgotten_request=False)
    card = card_index("S:3")
    assert constraints.matrix[card, seat_index("B2")] == CONFIRMED
    assert constraints.matrix[card, seat_index("B1")] == IMPOSSIBLE


def test_empty_handed_players_cannot_own_active_cards() -> None:
    observation = parse_observation(
        make_observation(
            own_hand=_hand(),
            counts={"A1": 9, "B1": 0, "A2": 9, "B2": 9, "A3": 9, "B3": 18},
        )
    )
    constraints = deduce_constraints(observation, [], forgotten_request=False)
    assert constraints.matrix[card_index("S:3"), seat_index("B1")] == IMPOSSIBLE


def test_contradictory_confirmed_owners_are_recorded() -> None:
    observation = parse_observation(make_observation(own_hand=["S:3"] + _hand()[1:]))
    event = ObservedEvent(
        event_id="r1",
        observed_revision=1,
        observation_index=0,
        event_type="request",
        card_id="S:3",
        set_id=1,
        requester_id="B1",
        target_id="A1",
        actor_id="B1",
        request_succeeded=True,
        observed_turn_id="t1",
    )
    constraints = deduce_constraints(observation, [event], forgotten_request=False)
    assert constraints.contradictions


def test_endgame_eligibility_excludes_unheld_sets() -> None:
    observation = parse_observation(
        make_observation(
            phase_kind="endgame_idle",
            own_hand=_hand(),
            legal={"kind": "endgame_idle", "eligibleSetIds": [2]},
        )
    )
    constraints = deduce_constraints(observation, [], forgotten_request=False)
    assert constraints.matrix[card_index("S:3"), seat_index("A1")] == IMPOSSIBLE
    held_set = [card_index(card_id) for card_id in cards_in_set(2)]
    assert any(constraints.own_hand_mask[card] for card in held_set)


def test_joint_confidence_is_unavailable_when_no_feasible_assignment_exists() -> None:
    observation = parse_observation(
        make_observation(
            own_hand=[],
            counts={"A1": 0, "B1": 0, "A2": 0, "B2": 0, "A3": 0, "B3": 0},
        )
    )
    constraints = deduce_constraints(observation, [], forgotten_request=False)
    assert constraints.contradictions
    beliefs = reconstruct_beliefs(observation, constraints, sample_seed=1)
    assert not beliefs.set_available.any()


def test_joint_own_team_probability_is_not_mean_of_marginals() -> None:
    observation = parse_observation(make_observation(own_hand=_hand()))
    constraints = deduce_constraints(observation, [], forgotten_request=False)
    logits = np.zeros((54, 6))
    beliefs = reconstruct_beliefs(observation, constraints, logits=logits, sample_seed=3)
    set_cards = [card_index(card_id) for card_id in cards_in_set(1)]
    mean_team = float(
        np.mean(
            [
                beliefs.ownership[card, seat_index("A1")]
                + beliefs.ownership[card, seat_index("A2")]
                + beliefs.ownership[card, seat_index("A3")]
                for card in set_cards
            ]
        )
    )
    if beliefs.set_available[0]:
        assert beliefs.set_beliefs[0, OWN_TEAM] <= mean_team + 1e-6


def test_reconstruction_is_deterministic_for_identical_inputs() -> None:
    observation = parse_observation(make_observation(own_hand=_hand()))
    constraints = deduce_constraints(observation, [], forgotten_request=False)
    first = reconstruct_beliefs(observation, constraints, sample_seed=4)
    second = reconstruct_beliefs(observation, constraints, sample_seed=4)
    assert np.allclose(first.ownership, second.ownership)
    assert np.allclose(first.set_beliefs, second.set_beliefs)
