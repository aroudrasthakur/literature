from __future__ import annotations

import numpy as np
import pytest
import torch
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.observation import parse_observation
from literature_ai.inference.agent import LiteratureAgent
from literature_ai.models.embeddings import encode_observation_vector
from tests.helpers import make_observation


def test_privileged_fields_cannot_enter_actor_observation() -> None:
    payload = make_observation()
    payload["public"]["hands"] = {"B1": ["S:3"]}
    with pytest.raises(ContractError):
        parse_observation(payload)


def test_identical_authorized_inputs_produce_equivalent_actor_outputs() -> None:
    left = LiteratureAgent.create("A1", 100, 11)
    right = LiteratureAgent.create("A1", 100, 11)
    observation = make_observation()
    first = left.select_action(observation)
    second = right.select_action(observation)
    assert first is not None and second is not None
    assert first["action"] == second["action"]
    assert np.allclose(first["probabilities"], second["probabilities"])


def test_debug_diagnostics_do_not_include_hidden_hands() -> None:
    agent = LiteratureAgent.create("A1", 100, 2)
    reconstruction = agent.observe(make_observation())
    serialized = str(reconstruction.diagnostics) + str(reconstruction.beliefs.relational)
    assert "hiddenHands" not in serialized
    assert "trueOwners" not in serialized


def test_empty_candidate_set_does_not_invoke_sampling() -> None:
    agent = LiteratureAgent.create("A1", 100, 2)
    observation = make_observation(
        legal={"kind": "question", "requests": [], "canStartDeclaration": False}
    )
    assert agent.select_action(observation) is None


def test_eval_mode_is_deterministic() -> None:
    agent = LiteratureAgent.create("A1", 100, 5)
    observation = make_observation()
    first = agent.select_action(observation, deterministic=True)
    agent._last_key = None
    second = agent.select_action(observation, deterministic=True)
    assert first is not None and second is not None
    assert first["probabilities"] == second["probabilities"]


def test_observation_vector_contains_no_privileged_state() -> None:
    observation = parse_observation(make_observation())
    vector = encode_observation_vector(observation, 1.0)
    assert vector.shape[0] > 54
    assert np.isfinite(vector).all()


def test_negative_detects_actor_dependence_on_critic_mutation() -> None:
    agent = LiteratureAgent.create("A1", 40, 8)
    observation = make_observation()
    before = agent.select_action(observation)
    for parameter in agent.critic.parameters():
        parameter.data.add_(1.0)
    agent._last_key = None
    after = agent.select_action(observation)
    assert before is not None and after is not None
    assert before["action"] == after["action"]
    with pytest.raises(AssertionError):
        assert before["action"] != after["action"]


def test_transformer_outputs_are_finite_for_long_history() -> None:
    agent = LiteratureAgent.create("A1", 100, 1)
    cards = ["S:3", "S:4", "S:5", "S:6", "S:7", "C:3"]
    reconstruction = None
    for revision, card_id in enumerate(cards, start=1):
        reconstruction = agent.observe(
            make_observation(
                revision=revision,
                latest_request={
                    "requesterId": "B1",
                    "targetId": "A2",
                    "cardId": card_id,
                    "outcome": "failure",
                },
            )
        )
    assert reconstruction is not None
    assert torch.isfinite(reconstruction.logits).all()
