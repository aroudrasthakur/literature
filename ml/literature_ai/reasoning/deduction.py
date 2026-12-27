from __future__ import annotations

import numpy as np

from literature_ai.contracts.catalog import (
    CARD_COUNT,
    CARD_IDS,
    card_index,
    cards_in_set,
    set_id_of,
)
from literature_ai.contracts.events import ObservedEvent
from literature_ai.contracts.observation import AuthorizedObservation
from literature_ai.contracts.seats import SEAT_IDS, seat_index, team_of
from literature_ai.reasoning.constraints import (
    CONFIRMED,
    ConstraintState,
    confirm_owner,
    empty_constraints,
    mark_impossible,
)


def deduce_constraints(
    observation: AuthorizedObservation,
    events: tuple[ObservedEvent, ...] | list[ObservedEvent],
    forgotten_request: bool,
) -> ConstraintState:
    state = empty_constraints()
    state.request_history_complete = not forgotten_request
    state.own_hand_mask = np.array(observation.own_hand_mask(), dtype=bool)
    state.resolved_mask = np.array(observation.resolved_mask(), dtype=bool)
    state.card_counts = np.array(observation.card_counts(), dtype=np.int16)
    observer = seat_index(observation.player_id)

    for index, resolved in enumerate(state.resolved_mask):
        if resolved:
            state.matrix[index, :] = 0

    for index, held in enumerate(state.own_hand_mask):
        if state.resolved_mask[index]:
            continue
        if held:
            confirm_owner(state, index, observer)
        else:
            mark_impossible(state, index, observer)

    for player in observation.players:
        if player.card_count == 0:
            owner = seat_index(player.player_id)
            for index in range(CARD_COUNT):
                if not state.resolved_mask[index]:
                    mark_impossible(state, index, owner)

    _apply_authorized_eligibility(state, observation)

    retained_requests = [event for event in events if event.event_type == "request"]
    state.evidence_ids = [event.event_id for event in events]

    for event in retained_requests:
        if event.card_id is None or event.requester_id is None or event.target_id is None:
            continue
        state.relational.append(
            {
                "kind": "same_set_possession",
                "player": event.requester_id,
                "setId": event.set_id,
                "excludedCard": event.card_id,
                "atObservation": event.observation_index,
                "evidenceId": event.event_id,
            }
        )
        if event.request_succeeded:
            state.relational.append(
                {
                    "kind": "transfer",
                    "cardId": event.card_id,
                    "from": event.target_id,
                    "to": event.requester_id,
                    "atObservation": event.observation_index,
                    "evidenceId": event.event_id,
                }
            )
        else:
            state.relational.append(
                {
                    "kind": "failed_request",
                    "cardId": event.card_id,
                    "requesterId": event.requester_id,
                    "targetId": event.target_id,
                    "atObservation": event.observation_index,
                    "evidenceId": event.event_id,
                    "requesterLackedCard": True,
                    "targetLackedCard": True,
                }
            )

    if state.request_history_complete:
        _replay_complete_request_history(state, retained_requests)

    _apply_count_consistency(state)
    return state


def _apply_authorized_eligibility(
    state: ConstraintState, observation: AuthorizedObservation
) -> None:
    legal = observation.legal_actions
    kind = legal.get("kind")
    observer = seat_index(observation.player_id)
    awarded = {set_id for set_id, _team in observation.awarded_sets}
    if kind in {"set_selection", "endgame_idle"}:
        eligible = {int(set_id) for set_id in legal.get("eligibleSetIds", [])}
        for set_id in range(1, 10):
            if set_id in awarded:
                continue
            cards = [card_index(card_id) for card_id in cards_in_set(set_id)]
            if set_id in eligible:
                state.relational.append(
                    {
                        "kind": "observer_holds_set_card",
                        "player": observation.player_id,
                        "setId": set_id,
                        "source": kind,
                    }
                )
            else:
                for card in cards:
                    if not state.resolved_mask[card]:
                        mark_impossible(state, card, observer)
    if kind == "question" and legal.get("canStartDeclaration") is False:
        for set_id in range(1, 10):
            if set_id in awarded:
                continue
            for card_id in cards_in_set(set_id):
                card = card_index(card_id)
                if not state.resolved_mask[card] and not state.own_hand_mask[card]:
                    mark_impossible(state, card, observer)
    if kind == "voting" and observation.phase_kind == "endgame_vote":
        set_id = observation.phase.get("setId")
        if isinstance(set_id, int) and legal.get("canVolunteer") is True:
            state.relational.append(
                {
                    "kind": "observer_holds_set_card",
                    "player": observation.player_id,
                    "setId": set_id,
                    "source": "endgame_volunteer",
                }
            )
        if (
            isinstance(set_id, int)
            and legal.get("canVolunteer") is False
            and observation.player_id not in observation.phase.get("volunteerIds", [])
            and team_of(observation.player_id) == observation.phase.get("remainingTeamId")
        ):
            for card_id in cards_in_set(set_id):
                card = card_index(card_id)
                if not state.resolved_mask[card]:
                    mark_impossible(state, card, observer)


def _replay_complete_request_history(
    state: ConstraintState, retained_requests: list[ObservedEvent]
) -> None:
    by_card: dict[int, list[ObservedEvent]] = {}
    for event in retained_requests:
        if event.card_id is None:
            continue
        by_card.setdefault(card_index(event.card_id), []).append(event)
    for card, history in by_card.items():
        if state.resolved_mask[card]:
            continue
        current_owner: int | None = None
        lacked_since_move: set[int] = set()
        for event in history:
            if event.requester_id is None or event.target_id is None:
                continue
            requester = seat_index(event.requester_id)
            target = seat_index(event.target_id)
            if event.request_succeeded:
                if current_owner is not None and current_owner != target:
                    state.contradictions.append(
                        f"card {CARD_IDS[card]} transfer source contradicts retained history"
                    )
                current_owner = requester
                lacked_since_move = set()
            else:
                if current_owner in {requester, target}:
                    state.contradictions.append(
                        f"card {CARD_IDS[card]} failed request contradicts retained owner"
                    )
                lacked_since_move.update({requester, target})
        if current_owner is not None:
            confirm_owner(state, card, current_owner)
        else:
            for owner in lacked_since_move:
                mark_impossible(state, card, owner)
        if current_owner is not None:
            for owner in lacked_since_move:
                if owner != current_owner:
                    mark_impossible(state, card, owner)


def _apply_count_consistency(state: ConstraintState) -> None:
    unresolved = [index for index in range(CARD_COUNT) if not state.resolved_mask[index]]
    confirmed_counts = np.zeros(6, dtype=np.int16)
    for index in unresolved:
        confirmed = np.flatnonzero(state.matrix[index] == CONFIRMED)
        if confirmed.size == 1:
            confirmed_counts[int(confirmed[0])] += 1
    for owner in range(6):
        if confirmed_counts[owner] > state.card_counts[owner]:
            state.contradictions.append(
                f"seat {SEAT_IDS[owner]} has more confirmed cards than its public count"
            )
        remaining_slots = int(state.card_counts[owner] - confirmed_counts[owner])
        unknown_cards = [
            index
            for index in unresolved
            if state.matrix[index, owner] != 0 and CONFIRMED not in state.matrix[index]
        ]
        if remaining_slots == 0:
            for index in unknown_cards:
                mark_impossible(state, index, owner)
        possible_for_owner = sum(1 for index in unresolved if state.matrix[index, owner] != 0)
        if possible_for_owner < state.card_counts[owner]:
            state.contradictions.append(
                f"seat {SEAT_IDS[owner]} cannot reach its public card count"
            )
    _ = set_id_of
