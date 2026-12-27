from __future__ import annotations

from literature_ai.contracts.catalog import card_index
from literature_ai.contracts.events import ObservedEvent
from literature_ai.contracts.observation import parse_observation
from literature_ai.contracts.seats import SeatMap
from literature_ai.features.strategic import diagnostic_matrices, extract_strategic_features
from literature_ai.reasoning.beliefs import reconstruct_beliefs
from literature_ai.reasoning.constraints import confirm_owner
from literature_ai.reasoning.deduction import deduce_constraints
from tests.helpers import make_observation


def test_ego_relative_orientation_places_self_first() -> None:
    observation = parse_observation(
        make_observation(
            player_id="B2",
            own_hand=["S:2"] * 0 + ["S:2", "C:2", "H:2", "D:2", "S:9", "C:9", "H:9", "D:9", "S:10"],
        )
    )
    constraints = deduce_constraints(observation, [], forgotten_request=False)
    beliefs = reconstruct_beliefs(observation, constraints)
    features = extract_strategic_features(observation, beliefs, [], current_index=0)
    mapping = SeatMap("B2")
    assert mapping.to_absolute(0) == "B2"
    assert features.values[0, 0, 0] > 0.0


def test_progressive_collection_increases_threat() -> None:
    observation = parse_observation(
        make_observation(own_hand=["C:2", "H:2", "D:2", "S:9", "C:9", "H:9", "D:9", "S:10", "C:10"])
    )
    low = deduce_constraints(observation, [], forgotten_request=False)
    high = deduce_constraints(observation, [], forgotten_request=False)
    confirm_owner(high, card_index("S:3"), 1)
    confirm_owner(high, card_index("S:4"), 1)
    confirm_owner(high, card_index("S:5"), 1)
    low_beliefs = reconstruct_beliefs(observation, low)
    high_beliefs = reconstruct_beliefs(observation, high)
    low_features = extract_strategic_features(observation, low_beliefs, [], 0)
    high_features = extract_strategic_features(observation, high_beliefs, [], 0)
    low_threat = diagnostic_matrices(low_features)["opponent_threat"]
    high_threat = diagnostic_matrices(high_features)["opponent_threat"]
    b1 = 3
    assert high_features.values[b1, 0, 0] > low_features.values[b1, 0, 0]
    assert high_threat[b1, 0] >= low_threat[b1, 0]


def test_set_inactivity_increases_without_related_events() -> None:
    observation = parse_observation(make_observation())
    constraints = deduce_constraints(observation, [], forgotten_request=False)
    beliefs = reconstruct_beliefs(observation, constraints)
    idle = extract_strategic_features(observation, beliefs, [], current_index=20)
    event = ObservedEvent(
        event_id="r1",
        observed_revision=1,
        observation_index=19,
        event_type="request",
        card_id="S:3",
        set_id=1,
        requester_id="B1",
        target_id="A1",
        actor_id="B1",
        request_succeeded=False,
        observed_turn_id="t1",
    )
    active = extract_strategic_features(observation, beliefs, [event], current_index=20)
    assert idle.values[0, 0, 7] > active.values[0, 0, 7]


def test_unavailable_joint_features_are_masked() -> None:
    observation = parse_observation(
        make_observation(
            own_hand=[],
            counts={"A1": 0, "B1": 0, "A2": 0, "B2": 0, "A3": 0, "B3": 0},
        )
    )
    constraints = deduce_constraints(observation, [], forgotten_request=False)
    beliefs = reconstruct_beliefs(observation, constraints)
    features = extract_strategic_features(observation, beliefs, [], 0)
    assert constraints.contradictions
    assert not features.available[:, :, 10].any()


def test_match_point_scores_are_observation_inputs_not_private_hands() -> None:
    observation = parse_observation(make_observation(scores={"A": 4, "B": 3}))
    assert observation.scores == {"A": 4, "B": 3}
    assert not hasattr(observation, "hands")
