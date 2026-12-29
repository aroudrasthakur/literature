from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np

from literature_ai.contracts.actions import ActionCandidate
from literature_ai.contracts.catalog import (
    CARD_COUNT,
    card_index,
    cards_in_set,
    is_card_id,
    is_set_id,
    require_card_id,
    require_set_id,
)
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.events import EVENT_TYPES, PRIVATE_EVENT_TYPES, ActorHistoryEvent
from literature_ai.contracts.observation import PHASES
from literature_ai.contracts.seats import PLAYER_COUNT, SEAT_IDS

TRAINING_VIEW_SCHEMA = "literature-training-view/3"
PREVIOUS_TRAINING_VIEW_SCHEMA = "literature-training-view/2"
DATASET_SCHEMA = "literature-dataset/2"
PYTHON_SCHEMA_V1 = 1
OUTCOMES = ("win", "loss", "censored")
SPLITS = ("train", "validation", "test")
PRIVILEGED_KEYS = {
    "hands",
    "trueOwners",
    "hiddenHands",
    "privateLog",
    "gameState",
    "randomWords",
    "seed",
    "masterSeed",
    "splitSalt",
    "finalHands",
    "owners",
    "unknownMask",
    "labels",
    "tacticalEstimate",
    "dealFingerprint",
    "gameId",
    "seatId",
    "playerId",
}
_ABSOLUTE_SEATS = frozenset(SEAT_IDS)
ACTOR_INPUT_FIELDS = {
    "difficulty",
    "remainingMs",
    "ownHand",
    "legalActions",
    "table",
    "history",
    "privateHistory",
    "pacing",
}
TABLE_FIELDS = {"phase", "cardCounts", "scores", "awardedSets", "latestRequest"}
PUBLIC_HISTORY_FIELDS = {
    "eventsAgo",
    "msAgo",
    "missingLater",
    "requestsAgo",
    "event",
    "cardCountChanges",
    "context",
}
PRIVATE_HISTORY_FIELDS = {
    "eventsAgo",
    "missingLater",
    "requestsAgo",
    "event",
    "context",
}
TARGET_FIELDS = {
    "gameId",
    "action",
    "actionProbability",
    "owners",
    "unknownMask",
    "outcome",
}
VIEW_FIELDS = {
    "schemaVersion",
    "datasetSchema",
    "gameId",
    "dealGroupId",
    "split",
    "provenance",
    "termination",
    "truncated",
    "decisionId",
    "input",
    "targets",
    "metadata",
}
METADATA_FIELDS = {
    "policyId",
    "decisionSource",
    "disposition",
    "informationRegime",
    "eligibility",
}
ELIGIBILITY_FIELDS = {"ownership", "imitation", "value"}


@dataclass
class TrainingViewExample:
    game_id: str
    deal_group_id: str
    split: str
    decision_id: str
    difficulty: int
    input: dict[str, Any]
    targets: dict[str, Any]
    history: list[ActorHistoryEvent]
    outcome: str
    truncated: bool
    owners: np.ndarray
    unknown_mask: np.ndarray
    unresolved_mask: np.ndarray
    metadata: dict[str, Any]
    schema_version: str = TRAINING_VIEW_SCHEMA
    dataset_schema: str = DATASET_SCHEMA
    provenance: str = "natural"

    def validate(self) -> None:
        parse_training_view(
            {
                "schemaVersion": self.schema_version,
                "datasetSchema": self.dataset_schema,
                "gameId": self.game_id,
                "dealGroupId": self.deal_group_id,
                "split": self.split,
                "provenance": self.provenance,
                "termination": "truncated" if self.truncated else "finished",
                "truncated": self.truncated,
                "decisionId": self.decision_id,
                "input": self.input,
                "targets": self.targets,
                "metadata": self.metadata,
            }
        )


def reject_schema_version(version: object) -> None:
    if version == PYTHON_SCHEMA_V1 or version == "1" or version == "literature-dataset/1":
        raise ContractError(
            "Python schema version 1 is not accepted; training consumes literature-training-view/3"
        )
    if version == PREVIOUS_TRAINING_VIEW_SCHEMA:
        raise ContractError(
            "literature-training-view/2 is not accepted; version 3 carries decision metadata"
        )
    if version != TRAINING_VIEW_SCHEMA:
        raise ContractError(f"unsupported training schema version: {version!r}")


def parse_training_view(payload: dict[str, Any]) -> TrainingViewExample:
    if not isinstance(payload, dict):
        raise ContractError("training view must be an object")
    reject_schema_version(payload.get("schemaVersion"))
    _require_keys(payload, VIEW_FIELDS, "training view")
    if payload.get("datasetSchema") != DATASET_SCHEMA:
        raise ContractError("training view dataset schema must be literature-dataset/2")
    split = payload.get("split")
    if split == "tactical_holdout":
        raise ContractError("tactical_holdout is never a training example")
    if split not in SPLITS:
        raise ContractError(f"unsupported training split: {split!r}")
    game_id = _require_text(payload.get("gameId"), "gameId")
    deal_group_id = _require_text(payload.get("dealGroupId"), "dealGroupId")
    decision_id = _require_text(payload.get("decisionId"), "decisionId")
    truncated = payload.get("truncated")
    if not isinstance(truncated, bool):
        raise ContractError("truncated must be a boolean")
    termination = payload.get("termination")
    if termination not in ("finished", "truncated"):
        raise ContractError("termination must be finished or truncated")
    if truncated != (termination == "truncated"):
        raise ContractError("truncated must match termination")
    provenance = payload.get("provenance")
    if provenance not in ("natural", "authored_deal", "branch", "scripted"):
        raise ContractError("provenance is missing or unsupported")
    actor_input = parse_actor_input(payload.get("input"))
    targets = parse_targets(payload.get("targets"), game_id, truncated)
    metadata = parse_metadata(
        payload.get("metadata"),
        truncated,
        targets,
        actor_input,
        str(payload.get("provenance")),
    )
    history = _merged_history(actor_input)
    owners = np.asarray(
        [-1 if owner is None else int(owner) for owner in targets["owners"]],
        dtype=np.int16,
    )
    unknown_mask = np.asarray(targets["unknownMask"], dtype=bool)
    _check_owner_labels(actor_input, owners, unknown_mask)
    unresolved_mask = np.asarray([owner is not None for owner in targets["owners"]], dtype=bool)
    return TrainingViewExample(
        game_id=game_id,
        deal_group_id=deal_group_id,
        split=str(split),
        decision_id=decision_id,
        difficulty=int(actor_input["difficulty"]),
        input=actor_input,
        targets=targets,
        history=history,
        outcome=str(targets["outcome"]),
        truncated=truncated,
        provenance=provenance,
        owners=owners,
        unknown_mask=unknown_mask,
        unresolved_mask=unresolved_mask,
        metadata=metadata,
    )


def parse_actor_input(payload: object) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ContractError("actor input must be an object")
    leaked = PRIVILEGED_KEYS.intersection(payload)
    if leaked:
        raise ContractError(f"actor input contains privileged keys: {sorted(leaked)}")
    _require_keys(payload, ACTOR_INPUT_FIELDS, "actor input")
    if _holds_unsafe_values(payload):
        _reject_unsafe_values(payload, "actor input")
    difficulty = payload.get("difficulty")
    if not isinstance(difficulty, int) or difficulty < 0 or difficulty > 100:
        raise ContractError("difficulty must be an integer from 0 to 100")
    remaining = payload.get("remainingMs")
    if not isinstance(remaining, int) or remaining < 1:
        raise ContractError("remainingMs must be a positive integer")
    own_hand = payload.get("ownHand")
    if not isinstance(own_hand, list) or any(not is_card_id(card) for card in own_hand):
        raise ContractError("ownHand must contain catalog card identifiers")
    if not isinstance(payload.get("legalActions"), dict):
        raise ContractError("legalActions must be an object")
    table = payload.get("table")
    if not isinstance(table, dict):
        raise ContractError("table must be an object")
    _require_keys(table, TABLE_FIELDS, "actor table")
    phase = table.get("phase")
    if not isinstance(phase, dict) or phase.get("kind") not in PHASES:
        raise ContractError("table phase is missing or unsupported")
    if phase.get("kind") == "finished":
        raise ContractError("actor input cannot describe a finished game")
    counts = table.get("cardCounts")
    if (
        not isinstance(counts, list)
        or len(counts) != PLAYER_COUNT
        or any(not isinstance(count, int) or count < 0 for count in counts)
    ):
        raise ContractError("cardCounts must contain six nonnegative integers")
    scores = table.get("scores")
    if (
        not isinstance(scores, dict)
        or set(scores) != {"own", "opponent"}
        or any(not isinstance(scores[key], int) for key in ("own", "opponent"))
    ):
        raise ContractError("scores must contain own and opponent integers")
    if not isinstance(table.get("awardedSets"), list):
        raise ContractError("awardedSets must be a list")
    latest = table.get("latestRequest")
    if latest is not None and not isinstance(latest, dict):
        raise ContractError("latestRequest must be an object or null")
    _parse_history(payload.get("history"), private=False)
    _parse_history(payload.get("privateHistory"), private=True)
    pacing = payload.get("pacing")
    if not isinstance(pacing, dict) or "known" not in pacing:
        raise ContractError("pacing must declare whether it is known")
    if pacing["known"] is True:
        if not isinstance(pacing.get("events"), int) or pacing["events"] < 0:
            raise ContractError("known pacing requires a nonnegative event count")
    elif pacing["known"] is not False:
        raise ContractError("pacing.known must be a boolean")
    return payload


APPROVED_IMITATION_POLICIES = frozenset(
    {
        "heuristic-balanced/1/4c55be1d",
        "heuristic-cautious/1/3538c124",
        "heuristic-bold/1/339f62ef",
    }
)
RANDOM_POLICY = re.compile(r"^random-legal(?:/1)?$")
ELIGIBILITY_CONTRACT = "literature-imitation-eligibility/1"
REEXPORT_HINT = (
    "re-export literature-training-view/3 from the canonical literature-dataset/2 tables"
)


def approved_imitation_policy(policy_id: str) -> bool:
    return policy_id in APPROVED_IMITATION_POLICIES


def random_policy(policy_id: str) -> bool:
    return RANDOM_POLICY.fullmatch(policy_id) is not None


def count_ego_legal_actions(legal: dict[str, Any]) -> int:
    return len(enumerate_ego_candidates(legal))


def expected_eligibility(
    metadata: dict[str, Any],
    targets: dict[str, Any],
    actor_input: dict[str, Any],
    provenance: str,
    truncated: bool,
) -> dict[str, bool]:
    authorized = metadata.get("informationRegime") == "authorized"
    natural = provenance == "natural"
    policy_id = str(metadata.get("policyId", ""))
    random = metadata.get("decisionSource") == "random" or random_policy(policy_id)
    approved = approved_imitation_policy(policy_id)
    forced = count_ego_legal_actions(actor_input["legalActions"]) <= 1
    return {
        "ownership": authorized and natural,
        "imitation": (
            authorized
            and natural
            and not random
            and approved
            and metadata.get("disposition") == "ACT"
            and targets.get("action") is not None
            and not forced
        ),
        "value": (not truncated) and targets.get("outcome") in ("win", "loss") and natural,
    }


def parse_metadata(
    payload: object,
    truncated: bool,
    targets: dict[str, Any],
    actor_input: dict[str, Any],
    provenance: str,
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ContractError("training view metadata must be an object")
    leaked = PRIVILEGED_KEYS.intersection(payload)
    if leaked:
        raise ContractError(f"metadata contains privileged keys: {sorted(leaked)}")
    _require_keys(payload, METADATA_FIELDS, "metadata")
    if not isinstance(payload.get("policyId"), str) or not payload["policyId"]:
        raise ContractError("metadata.policyId is required")
    if payload.get("decisionSource") not in ("policy", "random"):
        raise ContractError("decisionSource must be policy or random")
    if payload.get("disposition") not in ("ACT", "WAIT"):
        raise ContractError("disposition must be ACT or WAIT")
    if payload.get("informationRegime") != "authorized":
        raise ContractError("training views require the authorized information regime")
    eligibility = payload.get("eligibility")
    if not isinstance(eligibility, dict):
        raise ContractError("eligibility must be an object")
    _require_keys(eligibility, ELIGIBILITY_FIELDS, "eligibility")
    if any(not isinstance(eligibility[key], bool) for key in ELIGIBILITY_FIELDS):
        raise ContractError("eligibility flags must be booleans")
    expected = expected_eligibility(payload, targets, actor_input, provenance, truncated)
    if eligibility != expected:
        raise ContractError(f"eligibility metadata conflicts with the decision; {REEXPORT_HINT}")
    if truncated and eligibility["value"]:
        raise ContractError("a censored outcome cannot be value-eligible")
    if eligibility["value"] and targets.get("outcome") == "censored":
        raise ContractError("a censored outcome cannot be value-eligible")
    return payload


def parse_targets(payload: object, game_id: str, truncated: bool) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ContractError("targets must be an object")
    _require_keys(payload, TARGET_FIELDS, "targets")
    if payload.get("gameId") != game_id:
        raise ContractError("targets.gameId must match the training view")
    owners = payload.get("owners")
    unknown = payload.get("unknownMask")
    if not isinstance(owners, list) or len(owners) != CARD_COUNT:
        raise ContractError("owners must have length 54")
    if not isinstance(unknown, list) or len(unknown) != CARD_COUNT:
        raise ContractError("unknownMask must have length 54")
    for owner in owners:
        if owner is not None and (not isinstance(owner, int) or owner < 0 or owner > 5):
            raise ContractError("owners must be relative seats or null")
    if any(not isinstance(flag, bool) for flag in unknown):
        raise ContractError("unknownMask must contain booleans")
    for owner, unknown_flag in zip(owners, unknown, strict=True):
        if unknown_flag and owner is None:
            raise ContractError("unknownMask cannot mark a resolved card")
    outcome = payload.get("outcome")
    if outcome not in OUTCOMES:
        raise ContractError("outcome must be win, loss or censored")
    if truncated and outcome != "censored":
        raise ContractError("a truncated game must carry a censored outcome")
    if not truncated and outcome == "censored":
        raise ContractError("a finished game cannot carry a censored outcome")
    action = payload.get("action")
    if action is not None and not isinstance(action, dict):
        raise ContractError("action must be an object or null")
    probability = payload.get("actionProbability")
    if probability is not None and (
        not isinstance(probability, (int, float)) or probability <= 0 or probability > 1
    ):
        raise ContractError("actionProbability must be a probability or null")
    return payload


def eligible_owners(actor_input: dict[str, Any]) -> np.ndarray:
    """Which relative seats could hold each card, as a [54, 6] boolean matrix.

    Uses only the current table and the actor's own hand: the actor holds exactly
    its own cards, a seat without cards holds none, and a resolved card has no
    owner. Past requests are not used, so this never narrows more than the actor
    can see at a glance.
    """
    counts = np.asarray(actor_input["table"]["cardCounts"])
    others = counts > 0
    others[0] = False
    eligible = np.tile(others, (CARD_COUNT, 1))
    for card_id in actor_input["ownHand"]:
        eligible[card_index(card_id)] = np.arange(PLAYER_COUNT) == 0
    eligible[_resolved_cards(actor_input)] = False
    return eligible


def _resolved_cards(actor_input: dict[str, Any]) -> list[int]:
    return [
        card_index(card_id)
        for awarded in actor_input["table"]["awardedSets"]
        for card_id in cards_in_set(int(awarded["setId"]))
    ]


def _check_owner_labels(
    actor_input: dict[str, Any], owners: np.ndarray, unknown_mask: np.ndarray
) -> None:
    """Labels must agree with what the actor can see, or the loss is masked wrongly."""
    unresolved = np.ones(CARD_COUNT, dtype=bool)
    unresolved[_resolved_cards(actor_input)] = False
    if not np.array_equal(owners >= 0, unresolved):
        raise ContractError("owner labels must cover exactly the unresolved cards")
    own_hand = np.zeros(CARD_COUNT, dtype=bool)
    own_hand[[card_index(card_id) for card_id in actor_input["ownHand"]]] = True
    if not np.array_equal(unknown_mask, unresolved & ~own_hand):
        raise ContractError("unknownMask must be the unresolved cards outside the actor's hand")
    cards = np.flatnonzero(unresolved)
    if not eligible_owners(actor_input)[cards, owners[cards]].all():
        raise ContractError("an owner label contradicts the visible table")


def absolute_seat(seat_id: str, relative: int) -> str:
    return SEAT_IDS[(SEAT_IDS.index(seat_id) + relative) % len(SEAT_IDS)]


def ego_action_to_engine(seat_id: str, action: dict[str, Any]) -> dict[str, Any]:
    kind = action.get("type")
    if kind == "REQUEST_CARD":
        return {
            "type": kind,
            "cardId": action["cardId"],
            "targetId": absolute_seat(seat_id, int(action["target"])),
        }
    if kind in {"SELECT_SET", "START_DECLARATION", "INITIATE_ENDGAME_VOTE", "VOLUNTEER"}:
        payload = {"type": kind}
        if "setId" in action:
            payload["setId"] = action["setId"]
        return payload
    if kind == "SELECT_TEAMMATE":
        return {
            "type": kind,
            "teammateId": absolute_seat(seat_id, int(action["teammate"])),
        }
    if kind == "CAST_VOTE":
        return {
            "type": kind,
            "candidateId": absolute_seat(seat_id, int(action["candidate"])),
        }
    if kind == "SUBMIT_DECLARATION":
        return {
            "type": kind,
            "assignments": [
                {
                    "cardId": item["cardId"],
                    "ownerId": absolute_seat(seat_id, int(item["owner"])),
                }
                for item in action.get("assignments", [])
            ],
        }
    raise ContractError(f"unsupported ego action: {kind}")


def enumerate_ego_candidates(legal: dict[str, Any]) -> list[ActionCandidate]:
    kind = legal.get("kind")
    candidates: list[ActionCandidate] = []
    if kind == "question":
        for request in legal.get("requests", []):
            candidates.append(
                ActionCandidate(
                    kind="REQUEST_CARD",
                    payload={
                        "type": "REQUEST_CARD",
                        "cardId": require_card_id(request.get("cardId")),
                        "target": _require_relative(request.get("target")),
                    },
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
        return _ego_assignment_candidates(legal)
    if kind == "teammate_selection":
        for teammate in legal.get("eligibleTeammates", []):
            candidates.append(
                ActionCandidate(
                    kind="SELECT_TEAMMATE",
                    payload={"type": "SELECT_TEAMMATE", "teammate": _require_relative(teammate)},
                )
            )
        return candidates
    if kind == "endgame_idle":
        for set_id in legal.get("eligibleSetIds", []):
            candidates.append(
                ActionCandidate(
                    kind="INITIATE_ENDGAME_VOTE",
                    payload={"type": "INITIATE_ENDGAME_VOTE", "setId": require_set_id(set_id)},
                )
            )
        return candidates
    if kind == "voting":
        if legal.get("canVolunteer"):
            candidates.append(ActionCandidate(kind="VOLUNTEER", payload={"type": "VOLUNTEER"}))
        if legal.get("canVote"):
            for candidate in legal.get("candidates", []):
                candidates.append(
                    ActionCandidate(
                        kind="CAST_VOTE",
                        payload={"type": "CAST_VOTE", "candidate": _require_relative(candidate)},
                    )
                )
        return candidates
    raise ContractError(f"unsupported legal action kind: {kind}")


def selected_ego_index(example: TrainingViewExample) -> int:
    candidates = enumerate_ego_candidates(example.input["legalActions"])
    return selected_candidate_index(candidates, example.targets.get("action"))


def selected_candidate_index(candidates: list[ActionCandidate], action: object) -> int:
    if not isinstance(action, dict):
        raise ContractError("imitation training view requires a target action")
    for index, candidate in enumerate(candidates):
        if candidate.payload == action or _same_action(candidate.payload, action):
            return index
    raise ContractError("demonstration action is not in the legal ego-relative mask")


def value_target(outcome: str) -> float | None:
    if outcome == "win":
        return 1.0
    if outcome == "loss":
        return 0.0
    if outcome == "censored":
        return None
    raise ContractError("outcome must be win, loss or censored")


def _parse_history(payload: object, *, private: bool) -> None:
    if not isinstance(payload, list):
        raise ContractError("history must be a list")
    allowed = PRIVATE_HISTORY_FIELDS if private else PUBLIC_HISTORY_FIELDS
    required = allowed - {"requestsAgo", "context"}
    previous_ago: int | None = None
    for index, entry in enumerate(payload):
        if not isinstance(entry, dict):
            raise ContractError("history entries must be objects")
        extra = set(entry) - allowed
        if extra:
            raise ContractError(f"history entry has unsupported fields: {sorted(extra)}")
        missing = required - set(entry)
        if missing:
            raise ContractError(f"history entry is missing fields: {sorted(missing)}")
        events_ago = entry.get("eventsAgo")
        if not isinstance(events_ago, int) or events_ago < 0:
            raise ContractError("eventsAgo must be a nonnegative integer")
        if previous_ago is not None and events_ago > previous_ago:
            raise ContractError("history must stay in oldest-first order")
        previous_ago = events_ago
        missing_later = entry.get("missingLater")
        if not isinstance(missing_later, int) or missing_later < 0:
            raise ContractError("missingLater must be a nonnegative integer")
        if missing_later > 0 and "requestsAgo" in entry:
            raise ContractError("requestsAgo is omitted when later events are missing")
        if not private:
            if not isinstance(entry.get("msAgo"), int) or entry["msAgo"] < 0:
                raise ContractError("msAgo must be a nonnegative integer")
            changes = entry.get("cardCountChanges")
            if not isinstance(changes, list) or len(changes) != PLAYER_COUNT:
                raise ContractError("cardCountChanges must contain six integers")
        event = entry.get("event")
        if not isinstance(event, dict) or event.get("kind") not in EVENT_TYPES:
            kind = None if not isinstance(event, dict) else event.get("kind")
            raise ContractError(f"unsupported event type: {kind}")
        kind = str(event["kind"])
        if private and kind not in PRIVATE_EVENT_TYPES:
            raise ContractError(f"private history cannot contain {kind}")
        if not private and kind in PRIVATE_EVENT_TYPES:
            raise ContractError(f"public history cannot contain {kind}")
        if kind == "own_ballot" and "candidate" not in event:
            raise ContractError("own_ballot events require the chosen candidate")
        if kind == "own_declaration" and "setId" not in event:
            raise ContractError("own_declaration events require a set identifier")
        if kind == "initial_hand":
            cards = event.get("cards")
            if not isinstance(cards, list) or len(cards) != 9:
                raise ContractError("initial_hand must contain nine cards")
        _ = index


def merged_actor_history(actor_input: dict[str, Any]) -> list[ActorHistoryEvent]:
    return _merged_history(actor_input)


def _merged_history(actor_input: dict[str, Any]) -> list[ActorHistoryEvent]:
    tagged: list[tuple[int, int, dict[str, Any], bool]] = []
    for entry in actor_input["history"]:
        tagged.append((int(entry["eventsAgo"]), 0, entry, False))
    for entry in actor_input["privateHistory"]:
        tagged.append((int(entry["eventsAgo"]), 1, entry, True))
    tagged.sort(key=lambda item: (-item[0], item[1]))
    return [_history_event(entry, private) for _ago, _order, entry, private in tagged]


def _history_event(entry: dict[str, Any], private: bool) -> ActorHistoryEvent:
    event = entry["event"]
    changes = entry.get("cardCountChanges")
    context = entry.get("context")
    card_id = event.get("cardId")
    set_id = event.get("setId")
    outcome = event.get("outcome")
    return ActorHistoryEvent(
        event_type=str(event["kind"]),
        observation_index=int(entry["eventsAgo"]),
        card_id=card_id if is_card_id(card_id) else None,
        set_id=set_id if is_set_id(set_id) else None,
        requester_id=_relative_seat(event.get("requester")),
        target_id=_relative_seat(
            event.get("target", event.get("candidate", event.get("teammate")))
        ),
        actor_id=_relative_seat(event.get("seat", event.get("declarer", event.get("activeSeat")))),
        request_succeeded=outcome == "success" if outcome in ("success", "failure") else None,
        ms_ago=int(entry.get("msAgo", 0)),
        missing_later=int(entry["missingLater"]),
        requests_ago=int(entry["requestsAgo"]) if "requestsAgo" in entry else None,
        card_count_delta=sum(map(abs, map(int, changes))) / 12.0 if changes else 0.0,
        context_code=_context_code(context) if context else 0.0,
        private=private,
    )


def _context_code(context: object) -> float:
    if not isinstance(context, dict):
        return 0.0
    code = 0.0
    if context.get("purpose") == "endgame":
        code = 1.0
    elif context.get("purpose") == "turn":
        code = 0.5
    if isinstance(context.get("setId"), int):
        code += context["setId"] / 20.0
    if isinstance(context.get("round"), int):
        code += min(context["round"], 8) / 20.0
    return code


def _ego_assignment_candidates(legal: dict[str, Any]) -> list[ActionCandidate]:
    set_id = require_set_id(legal.get("setId"))
    fixed = [require_card_id(card_id) for card_id in legal.get("fixedSelfCards", [])]
    choices = legal.get("choices", [])
    if not isinstance(choices, list):
        raise ContractError("assignment choices must be a list")
    choice_cards: list[str] = []
    option_lists: list[list[int]] = []
    for choice in choices:
        card_id = require_card_id(choice.get("cardId"))
        owners = [_require_relative(owner) for owner in choice.get("ownerOptions", [])]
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
        assignments = [{"cardId": card_id, "owner": 0} for card_id in fixed]
        assignments.extend(
            {"cardId": card_id, "owner": owner}
            for card_id, owner in zip(choice_cards, mapping, strict=True)
        )
        candidates.append(
            ActionCandidate(
                kind="SUBMIT_DECLARATION",
                payload={"type": "SUBMIT_DECLARATION", "assignments": assignments},
            )
        )
    return candidates


def _same_action(left: dict[str, Any], right: dict[str, Any]) -> bool:
    if left.get("type") != right.get("type"):
        return False
    if left.get("type") == "SUBMIT_DECLARATION":
        return _assignment_pairs(left.get("assignments")) == _assignment_pairs(
            right.get("assignments")
        )
    return all(left.get(key) == right.get(key) for key in set(left) | set(right) if key != "type")


def _assignment_pairs(assignments: object) -> tuple[tuple[str, int], ...]:
    if not isinstance(assignments, list):
        raise ContractError("declaration assignments must be a list")
    pairs = []
    for item in assignments:
        if not isinstance(item, dict):
            raise ContractError("declaration assignments must be objects")
        pairs.append((require_card_id(item.get("cardId")), _require_relative(item.get("owner"))))
    return tuple(sorted(pairs))


def _require_relative(value: object) -> int:
    if not isinstance(value, int) or value < 0 or value > 5:
        raise ContractError("ego-relative seats must be integers from 0 to 5")
    return value


def _relative_seat(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, int) and 0 <= value <= 5:
        return value
    return None


def _require_keys(payload: dict[str, Any], required: set[str], label: str) -> None:
    missing = required - set(payload)
    extra = set(payload) - required
    if missing:
        raise ContractError(f"{label} is missing fields: {sorted(missing)}")
    if extra:
        raise ContractError(f"{label} has unsupported fields: {sorted(extra)}")


def _require_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ContractError(f"{label} is required")
    return value


def _holds_unsafe_values(value: object) -> bool:
    """The check of `_reject_unsafe_values`, without building a path for every value."""
    if isinstance(value, dict):
        if not PRIVILEGED_KEYS.isdisjoint(value):
            return True
        items: Any = value.values()
    elif isinstance(value, list):
        items = value
    else:
        return isinstance(value, str) and value in _ABSOLUTE_SEATS
    for item in items:
        kind = type(item)
        if kind is int or kind is bool or item is None:
            continue
        if kind is str:
            if item in _ABSOLUTE_SEATS:
                return True
        elif _holds_unsafe_values(item):
            return True
    return False


def _reject_unsafe_values(value: object, path: str) -> None:
    """Refuse absolute seats and privileged fields at any depth, and name the place."""
    if isinstance(value, str) and value in SEAT_IDS:
        raise ContractError(f"{path} contains an absolute seat identifier")
    if isinstance(value, dict):
        leaked = PRIVILEGED_KEYS.intersection(value)
        if leaked:
            raise ContractError(f"{path} contains privileged keys: {sorted(leaked)}")
        for key, item in value.items():
            _reject_unsafe_values(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_unsafe_values(item, f"{path}[{index}]")
