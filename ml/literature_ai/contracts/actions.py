from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any

from literature_ai.contracts.catalog import cards_in_set, require_card_id, require_set_id
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.observation import AuthorizedObservation
from literature_ai.contracts.seats import require_player_id

ACTION_KINDS = (
    "REQUEST_CARD",
    "START_DECLARATION",
    "SELECT_SET",
    "SUBMIT_DECLARATION",
    "SELECT_TEAMMATE",
    "INITIATE_ENDGAME_VOTE",
    "VOLUNTEER",
    "CAST_VOTE",
)


@dataclass(frozen=True)
class ActionCandidate:
    kind: str
    payload: dict[str, Any]

    def validate(self) -> None:
        if self.kind not in ACTION_KINDS:
            raise ContractError(f"unsupported action kind: {self.kind}")


def enumerate_legal_candidates(observation: AuthorizedObservation) -> list[ActionCandidate]:
    legal = observation.legal_actions
    kind = legal.get("kind")
    candidates: list[ActionCandidate] = []
    if kind in (None, "none"):
        return candidates
    if kind == "question":
        for request in legal.get("requests", []):
            card_id = require_card_id(request.get("cardId"))
            target_id = require_player_id(request.get("targetId"))
            candidates.append(
                ActionCandidate(
                    kind="REQUEST_CARD",
                    payload={"type": "REQUEST_CARD", "cardId": card_id, "targetId": target_id},
                )
            )
        if legal.get("canStartDeclaration"):
            candidates.append(
                ActionCandidate(
                    kind="START_DECLARATION",
                    payload={"type": "START_DECLARATION"},
                )
            )
        return candidates
    if kind == "set_selection":
        for set_id in legal.get("eligibleSetIds", []):
            candidates.append(
                ActionCandidate(
                    kind="SELECT_SET",
                    payload={"type": "SELECT_SET", "setId": require_set_id(set_id)},
                )
            )
        return candidates
    if kind == "assignment":
        return _assignment_candidates(observation.player_id, legal)
    if kind == "teammate_selection":
        for teammate_id in legal.get("eligibleTeammateIds", []):
            candidates.append(
                ActionCandidate(
                    kind="SELECT_TEAMMATE",
                    payload={
                        "type": "SELECT_TEAMMATE",
                        "teammateId": require_player_id(teammate_id),
                    },
                )
            )
        return candidates
    if kind == "endgame_idle":
        for set_id in legal.get("eligibleSetIds", []):
            candidates.append(
                ActionCandidate(
                    kind="INITIATE_ENDGAME_VOTE",
                    payload={
                        "type": "INITIATE_ENDGAME_VOTE",
                        "setId": require_set_id(set_id),
                    },
                )
            )
        return candidates
    if kind == "voting":
        if legal.get("canVolunteer"):
            candidates.append(ActionCandidate(kind="VOLUNTEER", payload={"type": "VOLUNTEER"}))
        if legal.get("canVote"):
            for candidate_id in legal.get("candidateIds", []):
                candidates.append(
                    ActionCandidate(
                        kind="CAST_VOTE",
                        payload={
                            "type": "CAST_VOTE",
                            "candidateId": require_player_id(candidate_id),
                        },
                    )
                )
        return candidates
    raise ContractError(f"unsupported legal action kind: {kind}")


def _assignment_candidates(declarer_id: str, legal: dict[str, Any]) -> list[ActionCandidate]:
    set_id = require_set_id(legal.get("setId"))
    fixed = [require_card_id(card_id) for card_id in legal.get("fixedSelfCards", [])]
    choices = legal.get("choices", [])
    if not isinstance(choices, list):
        raise ContractError("assignment choices must be a list")
    choice_cards: list[str] = []
    option_lists: list[list[str]] = []
    for choice in choices:
        card_id = require_card_id(choice.get("cardId"))
        owners = [require_player_id(owner) for owner in choice.get("ownerOptions", [])]
        if not owners:
            raise ContractError("assignment ownerOptions cannot be empty")
        choice_cards.append(card_id)
        option_lists.append(owners)
    expected = set(cards_in_set(set_id))
    if set(fixed).union(choice_cards) != expected:
        raise ContractError("assignment cards must cover the locked set")
    mappings = list(product(*option_lists)) if option_lists else [()]
    if len(mappings) > 32:
        raise ContractError("assignment candidate count exceeds the structural bound of 32")
    candidates: list[ActionCandidate] = []
    for mapping in mappings:
        assignments = [{"cardId": card_id, "ownerId": declarer_id} for card_id in fixed]
        assignments.extend(
            {"cardId": card_id, "ownerId": owner_id}
            for card_id, owner_id in zip(choice_cards, mapping, strict=True)
        )
        candidates.append(
            ActionCandidate(
                kind="SUBMIT_DECLARATION",
                payload={"type": "SUBMIT_DECLARATION", "assignments": assignments},
            )
        )
    return candidates
