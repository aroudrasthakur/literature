from __future__ import annotations

import numpy as np
import pytest
import torch
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.observation import parse_observation
from literature_ai.data.collate import collate_candidates, collate_supervised
from literature_ai.data.dataset import InMemorySupervisedDataset, validate_game_split
from literature_ai.models.config import ModelConfig
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.reasoning.constraints import POSSIBLE, empty_constraints
from literature_ai.training.config import TrainingConfig
from literature_ai.training.self_play import build_seat_agents
from literature_ai.training.supervised import masked_ownership_loss, train_supervised
from tests.helpers import make_observation
from tests.training.helpers import make_supervised_example


def _policy() -> TrainablePolicy:
    agents = build_seat_agents(3, 100, ModelConfig())
    return TrainablePolicy(agents["A1"].transformer, agents["A1"].actor, agents["A1"].critic)


def test_supervised_fixture_overfit_reduces_loss() -> None:
    example = make_supervised_example()
    train = InMemorySupervisedDataset([example, make_supervised_example("g-train-2")])
    validation = InMemorySupervisedDataset([make_supervised_example("g-val")])
    policy = _policy()
    before = policy.transformer.ownership_head.weight.detach().clone()
    config = TrainingConfig(supervised_epochs=6, batch_size=2, early_stopping_patience=6)
    result = train_supervised(policy, train, validation, config, torch.device("cpu"))
    after = policy.transformer.ownership_head.weight.detach()
    assert result["history"][-1]["train_loss"] <= result["history"][0]["train_loss"] + 1e-5
    assert "ece" in result["history"][-1]
    assert not torch.equal(before, after)


def test_constraint_contradiction_is_rejected() -> None:
    example = make_supervised_example()
    example.constraints[10, 1] = 0
    example.true_owners[10] = 1
    dataset = InMemorySupervisedDataset([example])
    batch = collate_supervised([dataset[0]], torch.device("cpu"))
    policy = _policy()
    encoded = policy.transformer(batch["observation_vectors"], batch["event_batch"])
    with pytest.raises(ContractError):
        masked_ownership_loss(
            encoded["ownership_logits"],
            batch["true_owners"],
            batch["unresolved_mask"],
            batch["unknown_owner_mask"],
            batch["constraints"],
        )


def test_resolved_cards_are_excluded_from_unknown_loss() -> None:
    example = make_supervised_example()
    example.unresolved_mask[:] = False
    example.unresolved_mask[20] = True
    example.unknown_owner_mask[:] = False
    example.unknown_owner_mask[20] = True
    batch = collate_supervised([example], torch.device("cpu"))
    policy = _policy()
    encoded = policy.transformer(batch["observation_vectors"], batch["event_batch"])
    _loss, metrics = masked_ownership_loss(
        encoded["ownership_logits"],
        batch["true_owners"],
        batch["unresolved_mask"],
        batch["unknown_owner_mask"],
        batch["constraints"],
    )
    assert metrics["unknown_count"] == 1.0


def test_game_split_detects_leakage() -> None:
    left = InMemorySupervisedDataset([make_supervised_example("shared")])
    right = InMemorySupervisedDataset([make_supervised_example("shared")])
    with pytest.raises(ContractError):
        validate_game_split(left, right)


def test_frozen_encoder_does_not_update_during_actor_step() -> None:
    policy = _policy()
    policy.set_train_mode(freeze_belief_encoder=True)
    before = [parameter.detach().clone() for parameter in policy.transformer.parameters()]
    loss = policy.actor.scorer[0].weight.sum()
    loss.backward()
    optimizer = torch.optim.SGD(policy.actor.parameters(), lr=0.1)
    optimizer.step()
    after = list(policy.transformer.parameters())
    assert all(torch.equal(left, right) for left, right in zip(before, after, strict=True))


def test_ownership_gradients_reach_transformer() -> None:
    policy = _policy()
    policy.transformer.train()
    example = make_supervised_example()
    batch = collate_supervised([example], torch.device("cpu"))
    encoded = policy.transformer(batch["observation_vectors"], batch["event_batch"])
    loss, _metrics = masked_ownership_loss(
        encoded["ownership_logits"],
        batch["true_owners"],
        batch["unresolved_mask"],
        batch["unknown_owner_mask"],
        batch["constraints"],
    )
    loss.backward()
    grads = [
        parameter.grad.abs().sum()
        for parameter in policy.transformer.parameters()
        if parameter.grad is not None
    ]
    assert grads
    assert float(sum(grads)) > 0


def test_constrained_log_probs_are_differentiable() -> None:
    policy = _policy()
    logits = torch.zeros(1, 54, 6, requires_grad=True)
    constraints = empty_constraints()
    constraints.matrix[:] = POSSIBLE
    log_probs = policy.constrained_log_probs(logits, [constraints])
    log_probs.sum().backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_candidate_padding_and_masks() -> None:
    from literature_ai.contracts.actions import ActionCandidate

    features = [torch.zeros(6, 9, 12), torch.zeros(6, 9, 12)]
    scores = [torch.zeros(2), torch.zeros(2)]
    lists = [
        [ActionCandidate("START_DECLARATION", {"type": "START_DECLARATION"})],
        [
            ActionCandidate("START_DECLARATION", {"type": "START_DECLARATION"}),
            ActionCandidate(
                "REQUEST_CARD",
                {"type": "REQUEST_CARD", "cardId": "S:3", "targetId": "B1"},
            ),
        ],
    ]
    _reprs, mask = collate_candidates(lists, features, scores, torch.device("cpu"))
    assert mask.shape == (2, 2)
    assert bool(mask[0, 0]) and not bool(mask[0, 1])
    assert bool(mask[1, 0]) and bool(mask[1, 1])


def test_shared_weights_keep_independent_memory() -> None:
    agents = build_seat_agents(5, 100)
    assert agents["A1"].transformer is agents["B1"].transformer
    agents["A1"].memory.ingest_observation(parse_observation(make_observation()))
    assert agents["B1"].memory.events == ()
    agents["A1"].reset()
    assert agents["B1"].seed == 6


def test_agent_create_does_not_reset_global_torch_rng() -> None:
    torch.manual_seed(123)
    first = torch.rand(3)
    torch.manual_seed(123)
    from literature_ai.inference.agent import LiteratureAgent

    LiteratureAgent.create("A1", 100, 99)
    second = torch.rand(3)
    assert torch.equal(first, second)
    _ = np.zeros(1)


def test_training_and_inference_agree_in_eval_mode() -> None:
    agents = build_seat_agents(11, 100, ModelConfig())
    agent = agents["A1"]
    observation = parse_observation(make_observation())
    reconstruction = agent.observe(observation)
    policy = TrainablePolicy(agent.transformer, agent.actor, agent.critic)
    policy.set_eval_mode()
    encoded = policy.ownership_logits(
        [observation],
        [list(agent.memory.events)],
        [agent.difficulty.normalized],
        torch.device("cpu"),
    )
    assert torch.allclose(
        encoded["ownership_logits"][0],
        reconstruction.logits[0],
        atol=1e-5,
    )


def test_actor_scoring_rejects_empty_candidates() -> None:
    policy = _policy()
    observation = parse_observation(make_observation())
    with pytest.raises(ContractError):
        policy.score_candidates(
            observation,
            torch.zeros(1, 128),
            torch.zeros(1, 54, 128),
            torch.zeros(54, 6),
            torch.zeros(9, 3),
            torch.zeros(6, 9, 12),
            1.0,
            [],
            torch.device("cpu"),
        )
