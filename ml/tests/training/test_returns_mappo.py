from __future__ import annotations

import numpy as np
import pytest
import torch
from literature_ai.contracts.errors import ContractError
from literature_ai.training.advantages import (
    compute_rollout_advantages,
    generalized_advantage_estimation,
    normalize_advantages,
)
from literature_ai.training.config import TrainingConfig
from literature_ai.training.mappo import mappo_update, ppo_policy_loss
from literature_ai.training.returns import discounted_returns, interval_discounted_reward
from literature_ai.training.rollout_buffer import DecisionRecord, RolloutBuffer


def test_discounted_returns_match_manual_example() -> None:
    values = discounted_returns([1.0, 2.0, 3.0], gamma=0.5, terminated=True)
    assert values == [1.0 + 0.5 * (2.0 + 0.5 * 3.0), 2.0 + 0.5 * 3.0, 3.0]


def test_interval_rewards_account_for_intervening_transitions() -> None:
    rewards = [
        {"A1": 0.0},
        {"A1": 5.0},
        {"A1": 100.0},
    ]
    total = interval_discounted_reward(rewards, "A1", 0, 2, gamma=0.5)
    assert total == 0.0 + 0.5 * 5.0


def test_gae_propagates_terminal_reward_without_dummy_actions() -> None:
    advantages, returns = generalized_advantage_estimation(
        rewards=[0.0, 100.0],
        values=[0.0, 0.0],
        gamma=1.0,
        gae_lambda=1.0,
        terminated=True,
        truncated=False,
    )
    assert np.isclose(returns[0], 100.0)
    assert np.isclose(advantages[1], 100.0)
    normalized = normalize_advantages(advantages)
    assert np.isfinite(normalized).all()


def test_truncation_bootstraps_instead_of_treating_as_loss() -> None:
    advantages, returns = generalized_advantage_estimation(
        rewards=[0.0],
        values=[1.0],
        gamma=1.0,
        gae_lambda=1.0,
        terminated=False,
        truncated=True,
        bootstrap_value=4.0,
    )
    assert np.isclose(returns[0], 4.0)
    assert np.isclose(advantages[0], 3.0)


def _record(seat: str, transition: int, value: float = 0.0) -> DecisionRecord:
    return DecisionRecord(
        game_id="g",
        seat_id=seat,
        team_id="A" if seat.startswith("A") else "B",
        policy_version="v1",
        decision_index=transition,
        transition_index=transition,
        observation={},
        memory_event_ids=(),
        retained_events=(),
        forgotten_request=False,
        constraints=np.zeros((54, 6)),
        ownership=np.zeros((54, 6)),
        set_beliefs=np.zeros((9, 3)),
        set_available=np.zeros(9, dtype=bool),
        features=np.zeros((6, 9, 12)),
        candidates=[{"type": "START_DECLARATION"}],
        action_mask=np.array([True]),
        selected_index=0,
        old_log_prob=-0.1,
        old_value=value,
        critic_input={},
    )


def test_empty_handed_seat_receives_later_terminal_reward() -> None:
    buffer = RolloutBuffer("v1")
    buffer.add(_record("A1", 0))
    buffer.add(_record("B1", 1))
    buffer.add_transition_rewards({seat: 0.0 for seat in ("A1", "B1", "A2", "B2", "A3", "B3")})
    buffer.add_transition_rewards({seat: 0.0 for seat in ("A1", "B1", "A2", "B2", "A3", "B3")})
    terminal = {
        seat: 100.0 if seat.startswith("A") else -100.0
        for seat in ("A1", "B1", "A2", "B2", "A3", "B3")
    }
    buffer.add_transition_rewards(terminal)
    buffer.terminated = True
    records, _advantages, returns = compute_rollout_advantages(buffer, gamma=1.0, gae_lambda=1.0)
    a1 = next(record for record in records if record.seat_id == "A1")
    assert a1.rewards == [100.0]
    assert returns[records.index(a1)] == 100.0


def test_ppo_ratio_is_one_when_policy_is_unchanged() -> None:
    log_probs = torch.tensor([-0.2, -1.1])
    advantages = torch.tensor([1.0, -0.5])
    loss, stats = ppo_policy_loss(log_probs, log_probs, advantages, 0.2)
    assert torch.isfinite(loss)
    assert abs(stats["ratio_mean"] - 1.0) < 1e-6


def test_ppo_clips_positive_and_negative_advantages() -> None:
    new = torch.tensor([0.0, 0.0])
    old = torch.tensor([-1.0, -1.0])
    advantages = torch.tensor([1.0, -1.0])
    loss, stats = ppo_policy_loss(new, old, advantages, 0.2)
    assert stats["clip_fraction"] == 1.0
    assert torch.isfinite(loss)


def test_nonfinite_mappo_loss_is_rejected() -> None:
    from literature_ai.models.config import ModelConfig
    from literature_ai.models.trainable import TrainablePolicy
    from literature_ai.training.self_play import build_seat_agents

    agents = build_seat_agents(1, 100, ModelConfig())
    policy = TrainablePolicy(agents["A1"].transformer, agents["A1"].actor, agents["A1"].critic)
    actor = torch.optim.Adam(policy.actor.parameters(), lr=3e-4)
    critic = torch.optim.Adam(policy.critic.parameters(), lr=3e-4)
    with pytest.raises(ContractError):
        mappo_update(
            policy,
            torch.tensor([float("nan")]),
            torch.tensor([-0.2]),
            torch.tensor([1.0]),
            torch.tensor([0.0]),
            torch.tensor([1.0]),
            torch.tensor([0.1]),
            TrainingConfig(),
            actor,
            critic,
        )


def test_entropy_mask_ignores_illegal_actions() -> None:
    from literature_ai.models.config import ModelConfig
    from literature_ai.models.trainable import TrainablePolicy
    from literature_ai.training.self_play import build_seat_agents

    agents = build_seat_agents(2, 100, ModelConfig())
    policy = TrainablePolicy(agents["A1"].transformer, agents["A1"].actor, agents["A1"].critic)
    logits = torch.tensor([[2.0, 0.0, 9.0]])
    mask = torch.tensor([[True, True, False]])
    entropy = policy.entropy(logits, mask)
    log_probs = policy.action_log_probs(logits, mask)
    assert torch.isfinite(entropy)
    assert log_probs[0, 2] < -10
