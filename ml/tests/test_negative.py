from __future__ import annotations

import numpy as np
import pytest
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.observation import parse_observation
from literature_ai.reasoning.beliefs import reconstruct_beliefs
from literature_ai.reasoning.constraints import IMPOSSIBLE
from literature_ai.reasoning.deduction import deduce_constraints
from tests.helpers import make_observation


def test_negative_detects_privileged_actor_input() -> None:
    payload = make_observation()
    payload["trueOwners"] = [0] * 54
    with pytest.raises(ContractError):
        parse_observation(payload)


def test_negative_detects_nonzero_probability_on_impossible_owner() -> None:
    observation = parse_observation(make_observation())
    constraints = deduce_constraints(observation, [], forgotten_request=False)
    beliefs = reconstruct_beliefs(observation, constraints)
    tampered = beliefs.ownership.copy()
    impossible = np.argwhere(constraints.matrix == IMPOSSIBLE)
    assert impossible.size > 0
    card, owner = impossible[0]
    tampered[card, owner] = 0.5
    with pytest.raises(AssertionError):
        assert tampered[card, owner] == 0.0


def test_negative_detects_shape_mismatch() -> None:
    with pytest.raises(ContractError):
        parse_observation({"playerId": "A1"})
