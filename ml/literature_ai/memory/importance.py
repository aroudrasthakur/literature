from __future__ import annotations

from literature_ai.contracts.catalog import set_id_of
from literature_ai.contracts.events import ObservedEvent
from literature_ai.contracts.observation import AuthorizedObservation
from literature_ai.memory.relationships import relationship_map


def clip(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def compute_importance(
    events: list[ObservedEvent],
    observation: AuthorizedObservation,
    current_index: int,
    reinforcement_cap: float,
) -> dict[str, float]:
    related = relationship_map(events)
    own_cards = set(observation.own_hand)
    own_sets = {set_id_of(card_id) for card_id in observation.own_hand}
    awarded = {set_id for set_id, _team in observation.awarded_sets}
    scores: dict[str, float] = {}
    latest_by_set: dict[int, int] = {}
    for event in events:
        if event.set_id is not None:
            latest_by_set[event.set_id] = max(
                latest_by_set.get(event.set_id, -1), event.observation_index
            )
    for event in events:
        personal = 0.0
        if event.card_id in own_cards or observation.player_id in event.involved_players():
            personal = 1.0
        elif event.set_id is not None and event.set_id in own_sets:
            personal = 0.6
        set_activity = 0.0
        if event.set_id is not None:
            age = current_index - latest_by_set.get(event.set_id, event.observation_index)
            set_activity = clip(1.0 - age / 20.0)
            if event.set_id in awarded:
                set_activity *= 0.4
        information_gain = 0.2
        if event.event_type == "request":
            information_gain = 0.9 if event.request_succeeded else 0.7
        elif event.event_type in {"declaration_result", "set_locked"}:
            information_gain = 0.8
        reinforcement = clip(len(related[event.event_id]) / reinforcement_cap)
        salience = 0.5
        if event.event_type == "request" and event.request_succeeded:
            salience = 0.9
        elif event.event_type == "request":
            salience = 0.6
        importance = clip(
            0.30 * personal
            + 0.25 * set_activity
            + 0.20 * information_gain
            + 0.15 * reinforcement
            + 0.10 * salience
        )
        scores[event.event_id] = importance
    return scores
