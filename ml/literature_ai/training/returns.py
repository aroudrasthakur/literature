from __future__ import annotations

from literature_ai.contracts.seats import SEAT_IDS
from literature_ai.training.rollout_buffer import DecisionRecord, RolloutBuffer


def discounted_returns(
    rewards: list[float],
    gamma: float,
    bootstrap: float = 0.0,
    terminated: bool = False,
) -> list[float]:
    returns = [0.0] * len(rewards)
    running = 0.0 if terminated else bootstrap
    for index in range(len(rewards) - 1, -1, -1):
        running = rewards[index] + gamma * running
        returns[index] = running
    return returns


def accumulate_seat_rewards(records: list[DecisionRecord]) -> list[float]:
    return [sum(record.rewards) for record in records]


def interval_discounted_reward(
    transition_rewards: list[dict[str, float]],
    seat_id: str,
    start_transition: int,
    end_transition: int,
    gamma: float,
) -> float:
    """Discount rewards on accepted transitions in (start_transition, end_transition]."""
    total = 0.0
    step = 0
    for transition in range(start_transition + 1, end_transition + 1):
        index = transition - 1
        if index < 0 or index >= len(transition_rewards):
            break
        total += (gamma**step) * float(transition_rewards[index].get(seat_id, 0.0))
        step += 1
    return total


def seat_decision_windows(
    buffer: RolloutBuffer,
    seat_id: str,
) -> list[tuple[DecisionRecord, int, int]]:
    records = [record for record in buffer.records if record.seat_id == seat_id]
    windows: list[tuple[DecisionRecord, int, int]] = []
    final_transition = buffer.transition_count
    for index, record in enumerate(records):
        start = record.transition_index
        if index + 1 < len(records):
            end = records[index + 1].transition_index
        else:
            end = final_transition
        windows.append((record, start, end))
    return windows


def per_seat_interval_rewards(
    buffer: RolloutBuffer,
    gamma: float,
) -> dict[str, list[float]]:
    grouped: dict[str, list[float]] = {}
    for seat_id in SEAT_IDS:
        windows = seat_decision_windows(buffer, seat_id)
        grouped[seat_id] = [
            interval_discounted_reward(
                buffer.transition_rewards,
                seat_id,
                start,
                end,
                gamma,
            )
            for _record, start, end in windows
        ]
    return grouped
