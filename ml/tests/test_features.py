from __future__ import annotations

import numpy as np
from literature_ai.contracts.events import ObservedEvent
from literature_ai.contracts.observation import parse_observation
from literature_ai.features.strategic import diagnostic_matrices, extract_strategic_features
from literature_ai.reasoning.beliefs import reconstruct_beliefs
from literature_ai.reasoning.deduction import deduce_constraints
from tests.helpers import make_observation


def test_feature_tensor_shape_orientation_and_masks() -> None:
    observation = parse_observation(make_observation())
    constraints = deduce_constraints(observation, [], forgotten_request=False)
    beliefs = reconstruct_beliefs(observation, constraints)
    features = extract_strategic_features(observation, beliefs, [], current_index=0)
    assert features.values.shape == (6, 9, 12)
    assert np.isfinite(features.values).all()
    assert features.values.min() >= 0.0
    assert features.values.max() <= 1.0
    diagnostics = diagnostic_matrices(features)
    assert diagnostics["collection_progress"].shape == (6, 9)


def test_collection_progress_increases_with_confirmed_cards() -> None:
    observation = parse_observation(
        make_observation(own_hand=["S:2", "S:3", "S:4", "C:2", "H:2", "D:2", "S:9", "C:9", "H:9"])
    )
    constraints = deduce_constraints(observation, [], forgotten_request=False)
    beliefs = reconstruct_beliefs(observation, constraints)
    features = extract_strategic_features(observation, beliefs, [], current_index=0)
    assert features.values[0, 0, 0] > features.values[0, 1, 0]


def test_reinforced_request_chains_differ_from_isolated_requests() -> None:
    observation = parse_observation(make_observation())
    constraints = deduce_constraints(observation, [], forgotten_request=False)
    beliefs = reconstruct_beliefs(observation, constraints)
    isolated = [
        ObservedEvent(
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
    ]
    chained = isolated + [
        ObservedEvent(
            event_id="r2",
            observed_revision=2,
            observation_index=1,
            event_type="request",
            card_id="S:4",
            set_id=1,
            requester_id="B1",
            target_id="A2",
            actor_id="B1",
            request_succeeded=True,
            observed_turn_id="t1",
        )
    ]
    isolated_features = extract_strategic_features(observation, beliefs, isolated, 1)
    chained_features = extract_strategic_features(observation, beliefs, chained, 2)
    b1 = 3  # ego-relative: self, teammates, then opponents; B1 is first opponent of A1
    assert chained_features.values[b1, 0, 6] > isolated_features.values[b1, 0, 6]
    assert chained_features.values[b1, 0, 5] >= isolated_features.values[b1, 0, 5]
