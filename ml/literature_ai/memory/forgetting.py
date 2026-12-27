from __future__ import annotations

import math

from literature_ai.contracts.events import ObservedEvent
from literature_ai.contracts.memory import DifficultyConfig, MemoryConfig
from literature_ai.memory.rng import MemoryRng


def lambda_for(rating: int) -> float:
    if rating >= 100:
        return 0.0
    difficulty = rating / 100.0
    return 0.85 * (1.0 - difficulty) ** 1.4


def forget_probability(
    event: ObservedEvent,
    importance: float,
    current_index: int,
    rating: int,
    set_last_seen: dict[int, int],
    epsilon: float,
    strategic_relevance: float = 1.0,
) -> float:
    if rating >= 100:
        return 0.0
    age = max(0, current_index - event.observation_index)
    age_factor = min(1.0, age / 24.0)
    inactivity = 0.0
    if event.set_id is not None:
        inactivity = min(
            1.0, max(0, current_index - set_last_seen.get(event.set_id, current_index)) / 16.0
        )
    event_type_factor = (
        1.15 if event.event_type == "request" and event.request_succeeded is False else 1.0
    )
    hazard = (
        lambda_for(rating)
        * (1.0 - importance + epsilon)
        * (1.0 + age_factor)
        * (1.0 + inactivity)
        * event_type_factor
        * strategic_relevance
    )
    return 1.0 - math.exp(-hazard)


def apply_forgetting(
    events: list[ObservedEvent],
    importance: dict[str, float],
    current_index: int,
    difficulty: DifficultyConfig,
    config: MemoryConfig,
    rng: MemoryRng,
    saturation: dict[int, float] | None = None,
) -> tuple[list[ObservedEvent], list[ObservedEvent]]:
    if difficulty.retains_complete_history:
        return list(events), []
    set_last_seen: dict[int, int] = {}
    for event in events:
        if event.set_id is not None:
            set_last_seen[event.set_id] = max(
                set_last_seen.get(event.set_id, -1), event.observation_index
            )
    retained: list[ObservedEvent] = []
    evicted: list[ObservedEvent] = []
    for event in events:
        relevance = 1.0
        if saturation is not None and event.set_id is not None:
            relevance = saturation.get(event.set_id, 1.0)
        probability = forget_probability(
            event,
            importance[event.event_id],
            current_index,
            difficulty.rating,
            set_last_seen,
            config.epsilon,
            relevance,
        )
        if rng.random() < probability:
            evicted.append(event)
        else:
            retained.append(event)
    capacity = config.capacity_for(difficulty.rating)
    if capacity is not None and len(retained) > capacity:
        ranked = sorted(
            retained,
            key=lambda event: (importance[event.event_id], event.observation_index),
        )
        overflow = len(retained) - capacity
        victims = {event.event_id for event in ranked[:overflow]}
        kept: list[ObservedEvent] = []
        for event in retained:
            if event.event_id in victims:
                evicted.append(event)
            else:
                kept.append(event)
        retained = kept
    retained.sort(key=lambda event: event.observation_index)
    return retained, evicted
