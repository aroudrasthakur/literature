from __future__ import annotations

from literature_ai.contracts.events import ObservedEvent

RELATION_STRENGTHS = {
    "same_card_or_transfer": 1.00,
    "same_turn_same_set_same_target": 0.90,
    "same_turn_same_set_different_target": 0.80,
    "same_set": 0.60,
    "same_requester_target": 0.30,
    "shared_player": 0.10,
    "unrelated": 0.00,
}


def relationship_kind(
    left: ObservedEvent,
    right: ObservedEvent,
    consecutive_request_ids: set[tuple[str, str]] | None = None,
) -> str:
    if left.event_id == right.event_id:
        return "unrelated"
    if left.card_id and left.card_id == right.card_id:
        return "same_card_or_transfer"
    if _transfer_chain(left, right):
        return "same_card_or_transfer"
    pair = tuple(sorted((left.event_id, right.event_id)))
    consecutive = consecutive_request_ids is None or pair in consecutive_request_ids
    if (
        left.event_type == "request"
        and right.event_type == "request"
        and left.observed_turn_id
        and left.observed_turn_id == right.observed_turn_id
        and left.set_id == right.set_id
        and consecutive
    ):
        if left.target_id == right.target_id:
            return "same_turn_same_set_same_target"
        return "same_turn_same_set_different_target"
    if left.set_id is not None and left.set_id == right.set_id:
        return "same_set"
    if (
        left.requester_id
        and right.requester_id
        and {left.requester_id, left.target_id} == {right.requester_id, right.target_id}
    ):
        return "same_requester_target"
    if set(left.involved_players()) & set(right.involved_players()):
        return "shared_player"
    return "unrelated"


def relationship_strength(left: ObservedEvent, right: ObservedEvent) -> float:
    return RELATION_STRENGTHS[relationship_kind(left, right)]


def continuation_holds(
    previous: ObservedEvent,
    current: ObservedEvent,
    retained_requests: list[ObservedEvent] | None = None,
    history_complete: bool = True,
) -> bool:
    if not history_complete:
        return False
    holds = (
        previous.event_type == "request"
        and current.event_type == "request"
        and previous.request_succeeded is True
        and previous.observed_turn_id is not None
        and previous.observed_turn_id == current.observed_turn_id
        and previous.set_id == current.set_id
        and previous.requester_id == current.requester_id
        and current.observation_index > previous.observation_index
    )
    if not holds:
        return False
    if retained_requests is None:
        return True
    intervening = [
        event
        for event in retained_requests
        if previous.observation_index < event.observation_index < current.observation_index
    ]
    return not intervening


def _transfer_chain(left: ObservedEvent, right: ObservedEvent) -> bool:
    if left.event_type != "request" or right.event_type != "request":
        return False
    if not left.request_succeeded or not right.request_succeeded:
        return False
    if left.card_id != right.card_id:
        return False
    return left.requester_id == right.target_id or right.requester_id == left.target_id


def consecutive_request_pairs(events: list[ObservedEvent]) -> set[tuple[str, str]]:
    requests = [event for event in events if event.event_type == "request"]
    pairs: set[tuple[str, str]] = set()
    for index in range(len(requests) - 1):
        pairs.add(tuple(sorted((requests[index].event_id, requests[index + 1].event_id))))
    return pairs


def relationship_map(events: list[ObservedEvent]) -> dict[str, list[tuple[str, str, float]]]:
    related: dict[str, list[tuple[str, str, float]]] = {event.event_id: [] for event in events}
    consecutive = consecutive_request_pairs(events)
    for index, left in enumerate(events):
        for right in events[index + 1 :]:
            kind = relationship_kind(left, right, consecutive)
            strength = RELATION_STRENGTHS[kind]
            if strength <= 0:
                continue
            related[left.event_id].append((right.event_id, kind, strength))
            related[right.event_id].append((left.event_id, kind, strength))
    return related
