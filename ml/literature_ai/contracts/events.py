from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from literature_ai.contracts.catalog import is_card_id, is_set_id, set_id_of
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.seats import is_player_id

EVENT_TYPES = (
    "request",
    "turn_started",
    "selection_opened",
    "selection_cancelled",
    "set_locked",
    "assignment_started",
    "declaration_result",
    "teammate_selection_required",
    "teammate_selected",
    "vote_result",
    "voting_status",
    "endgame_started",
    "game_finished",
)


@dataclass(frozen=True)
class ObservedEvent:
    event_id: str
    observed_revision: int
    observation_index: int
    event_type: str
    card_id: str | None = None
    set_id: int | None = None
    requester_id: str | None = None
    target_id: str | None = None
    actor_id: str | None = None
    request_succeeded: bool | None = None
    observed_turn_id: str | None = None
    extra: tuple[tuple[str, str], ...] = ()

    def validate(self) -> None:
        if not self.event_id:
            raise ContractError("event_id is required")
        if self.event_type not in EVENT_TYPES:
            raise ContractError(f"unsupported event type: {self.event_type}")
        if self.observed_revision < 0 or self.observation_index < 0:
            raise ContractError("event indices must be nonnegative")
        if self.card_id is not None and not is_card_id(self.card_id):
            raise ContractError(f"unsupported card identifier: {self.card_id}")
        if self.set_id is not None and not is_set_id(self.set_id):
            raise ContractError(f"unsupported set identifier: {self.set_id}")
        for player_id in (self.requester_id, self.target_id, self.actor_id):
            if player_id is not None and not is_player_id(player_id):
                raise ContractError(f"unsupported player identifier: {player_id}")
        if self.event_type == "request":
            if self.card_id is None or self.requester_id is None or self.target_id is None:
                raise ContractError("request events require card, requester and target")
            if self.request_succeeded is None:
                raise ContractError("request events require an outcome")
            if self.set_id is None:
                raise ContractError("request events require a set identifier")
            if set_id_of(self.card_id) != self.set_id:
                raise ContractError("request set identifier does not match the card")

    def involved_players(self) -> tuple[str, ...]:
        players = [
            player_id
            for player_id in (self.requester_id, self.target_id, self.actor_id)
            if player_id is not None
        ]
        return tuple(dict.fromkeys(players))


def event_from_mapping(payload: dict[str, Any], observation_index: int) -> ObservedEvent:
    event = ObservedEvent(
        event_id=str(payload["eventId"]),
        observed_revision=int(payload["observedRevision"]),
        observation_index=observation_index,
        event_type=str(payload["eventType"]),
        card_id=payload.get("cardId"),
        set_id=payload.get("setId"),
        requester_id=payload.get("requesterId"),
        target_id=payload.get("targetId"),
        actor_id=payload.get("actorId"),
        request_succeeded=payload.get("requestSucceeded"),
        observed_turn_id=payload.get("observedTurnId"),
    )
    event.validate()
    return event
