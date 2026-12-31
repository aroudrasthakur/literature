from __future__ import annotations

import numpy as np

from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.seats import SEAT_IDS
from literature_ai.training.returns import interval_discounted_reward, seat_decision_windows
from literature_ai.training.rollout_buffer import DecisionRecord, RolloutBuffer
from literature_ai.training.value_normalization import ValueNormalizer


def generalized_advantage_estimation(
    rewards: list[float],
    values: list[float],
    gamma: float,
    gae_lambda: float,
    terminated: bool,
    truncated: bool,
    bootstrap_value: float = 0.0,
    step_counts: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    advantages = np.zeros(len(rewards), dtype=np.float64)
    last_gae = 0.0
    next_value = 0.0 if terminated and not truncated else bootstrap_value
    steps = step_counts or [1] * len(rewards)
    for index in range(len(rewards) - 1, -1, -1):
        last_step = index == len(rewards) - 1
        mask = 0.0 if terminated and last_step and not truncated else 1.0
        discount = gamma ** steps[index]
        delta = rewards[index] + discount * next_value * mask - values[index]
        last_gae = delta + discount * gae_lambda * mask * last_gae
        advantages[index] = last_gae
        next_value = values[index]
    returns = advantages + np.asarray(values, dtype=np.float64)
    return advantages, returns


def normalize_advantages(advantages: np.ndarray) -> np.ndarray:
    if advantages.size == 0:
        return advantages
    std = float(advantages.std())
    if std < 1e-8:
        return advantages - advantages.mean()
    return (advantages - advantages.mean()) / (std + 1e-8)


def compute_rollout_advantages(
    buffer: RolloutBuffer,
    gamma: float,
    gae_lambda: float,
    normalizer: ValueNormalizer | None = None,
) -> tuple[list[DecisionRecord], np.ndarray, np.ndarray]:
    """Advantages and returns in reward units. The buffer holds raw critic predictions."""
    scale = normalizer or ValueNormalizer()
    records: list[DecisionRecord] = []
    advantages: list[float] = []
    returns: list[float] = []
    for seat_id in SEAT_IDS:
        windows = seat_decision_windows(buffer, seat_id)
        if not windows:
            continue
        seat_records = [record for record, _start, _end in windows]
        rewards = [
            interval_discounted_reward(
                buffer.transition_rewards,
                seat_id,
                start,
                end,
                gamma,
            )
            for _record, start, end in windows
        ]
        values = [scale.denormalize(record.old_value) for record in seat_records]
        steps = [max(end - start, 1) for _record, start, end in windows]
        if buffer.terminated and not buffer.truncated:
            bootstrap = 0.0
        else:
            if seat_id not in buffer.bootstrap_values:
                raise ContractError(
                    "nonterminal rollout boundary is missing a seat bootstrap value"
                )
            bootstrap = scale.denormalize(buffer.bootstrap_values[seat_id])
        seat_advantages, seat_returns = generalized_advantage_estimation(
            rewards,
            values,
            gamma,
            gae_lambda,
            buffer.terminated,
            buffer.truncated,
            bootstrap_value=bootstrap,
            step_counts=steps,
        )
        for record, advantage, ret, reward in zip(
            seat_records, seat_advantages, seat_returns, rewards, strict=True
        ):
            record.rewards = [float(reward)]
            records.append(record)
            advantages.append(float(advantage))
            returns.append(float(ret))
    order = {id(record): index for index, record in enumerate(buffer.records)}
    packed = sorted(
        zip(records, advantages, returns, strict=True),
        key=lambda item: order[id(item[0])],
    )
    if not packed:
        return [], np.zeros(0), np.zeros(0)
    ordered_records, ordered_advantages, ordered_returns = zip(*packed, strict=True)
    return (
        list(ordered_records),
        np.asarray(ordered_advantages, dtype=np.float64),
        np.asarray(ordered_returns, dtype=np.float64),
    )
