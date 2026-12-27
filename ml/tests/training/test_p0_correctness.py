from __future__ import annotations

import numpy as np
import pytest
import torch
from literature_ai.contracts.actions import enumerate_legal_candidates
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.observation import parse_observation
from literature_ai.data.dataset import InMemorySupervisedDataset, split_supervised_by_game
from literature_ai.models.config import ModelConfig
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training.advantages import compute_rollout_advantages
from literature_ai.training.config import TrainingConfig
from literature_ai.training.imitation import train_behavior_cloning
from literature_ai.training.mappo import ppo_policy_loss
from literature_ai.training.rollout_buffer import RolloutBuffer
from literature_ai.training.self_play import build_seat_agents
from literature_ai.training.supervised import train_supervised
from tests.helpers import make_observation
from tests.training.helpers import make_supervised_example
from tests.training.test_returns_mappo import _record


def test_game_level_split_is_deterministic_and_disjoint() -> None:
    dataset = InMemorySupervisedDataset(
        [
            make_supervised_example("g1"),
            make_supervised_example("g1"),
            make_supervised_example("g2"),
            make_supervised_example("g3"),
        ]
    )
    train_a, val_a = split_supervised_by_game(dataset, 0.34, seed=4)
    train_b, val_b = split_supervised_by_game(dataset, 0.34, seed=4)
    assert train_a.game_ids() == train_b.game_ids()
    assert val_a.game_ids() == val_b.game_ids()
    assert train_a.game_ids().isdisjoint(val_a.game_ids())
    with pytest.raises(ContractError):
        split_supervised_by_game(
            InMemorySupervisedDataset([make_supervised_example("only")]), 0.5, 1
        )


def test_supervised_rejects_reused_validation_object() -> None:
    dataset = InMemorySupervisedDataset(
        [make_supervised_example("g1"), make_supervised_example("g2")]
    )
    agents = build_seat_agents(3, 100, ModelConfig())
    policy = TrainablePolicy(agents["A1"].transformer, agents["A1"].actor, agents["A1"].critic)
    with pytest.raises(ContractError):
        train_supervised(
            policy,
            dataset,
            dataset,
            TrainingConfig(supervised_epochs=1),
            torch.device("cpu"),
        )


def test_truncated_rollout_requires_boundary_bootstrap() -> None:
    buffer = RolloutBuffer("v1")
    buffer.add(_record("A1", 0, value=1.0))
    buffer.add_transition_rewards({seat: 0.0 for seat in ("A1", "B1", "A2", "B2", "A3", "B3")})
    buffer.truncated = True
    with pytest.raises(ContractError):
        compute_rollout_advantages(buffer, gamma=1.0, gae_lambda=1.0)
    buffer.bootstrap_values = {seat: 4.0 for seat in ("A1", "B1", "A2", "B2", "A3", "B3")}
    records, advantages, returns = compute_rollout_advantages(buffer, gamma=1.0, gae_lambda=1.0)
    assert records
    assert np.isclose(returns[0], 4.0)
    assert np.isclose(advantages[0], 3.0)


def test_variable_gap_gae_uses_transition_exponents() -> None:
    from literature_ai.training.advantages import generalized_advantage_estimation

    advantages, returns = generalized_advantage_estimation(
        rewards=[1.0, 1.0],
        values=[0.0, 0.0],
        gamma=0.5,
        gae_lambda=1.0,
        terminated=True,
        truncated=False,
        step_counts=[2, 1],
    )
    assert np.isclose(returns[1], 1.0)
    assert np.isclose(returns[0], 1.0 + (0.5**2) * 1.0)
    assert np.isfinite(advantages).all()


def test_ppo_positive_and_negative_clipping_values() -> None:
    new = torch.tensor([0.0])
    old = torch.tensor([-1.0])
    positive, _stats = ppo_policy_loss(new, old, torch.tensor([1.0]), 0.2)
    negative, _stats = ppo_policy_loss(new, old, torch.tensor([-1.0]), 0.2)
    ratio = float(torch.exp(new - old))
    assert ratio > 1.2
    assert torch.isclose(positive, torch.tensor(-1.2), atol=1e-5)
    assert torch.isclose(negative, torch.tensor(ratio), atol=1e-5)


def _imitation_example(game_id: str, selected: int = 0):
    from literature_ai.data.schema import DATASET_SCHEMA_VERSION, ImitationExample

    observation = make_observation()
    parsed = parse_observation(observation)
    candidates = [candidate.payload for candidate in enumerate_legal_candidates(parsed)]
    return ImitationExample(
        game_id=game_id,
        observation_index=0,
        observation=observation,
        history=[],
        difficulty=100,
        candidates=candidates,
        selected_index=min(selected, len(candidates) - 1),
        ruleset_id="literature-6p-v1.1",
        ruleset_version="1.2",
        schema_version=DATASET_SCHEMA_VERSION,
    )


def test_imitation_uses_fresh_forwards_across_batches() -> None:
    agents = build_seat_agents(8, 100, ModelConfig())
    policy = TrainablePolicy(agents["A1"].transformer, agents["A1"].actor, agents["A1"].critic)
    before = policy.actor.scorer[0].weight.detach().clone()
    examples = [_imitation_example("demo-1"), _imitation_example("demo-2", selected=1)]
    config = TrainingConfig(supervised_epochs=2, batch_size=1, seed=8)
    result = train_behavior_cloning(policy, examples, config, torch.device("cpu"))
    after = policy.actor.scorer[0].weight.detach()
    assert len(result["losses"]) == 4
    assert all(np.isfinite(result["losses"]))
    assert not torch.equal(before, after)


def test_imitation_rejects_cached_logits() -> None:
    agents = build_seat_agents(8, 100, ModelConfig())
    policy = TrainablePolicy(agents["A1"].transformer, agents["A1"].actor, agents["A1"].critic)
    with pytest.raises(ContractError):
        train_behavior_cloning(
            policy,
            [torch.zeros(2)],  # type: ignore[list-item]
            TrainingConfig(),
            torch.device("cpu"),
        )
