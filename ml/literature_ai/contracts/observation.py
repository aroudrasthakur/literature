from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from literature_ai.contracts.catalog import CARD_IDS, is_card_id, is_set_id, set_id_of
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.seats import PLAYER_COUNT, SEAT_IDS, is_player_id, team_of

PHASES = (
    "question",
    "set_selection",
    "assignment",
    "teammate_selection",
    "turn_vote",
    "endgame_idle",
    "endgame_vote",
    "finished",
)
PRIVILEGED_KEYS = {
    "hands",
    "trueOwners",
    "hiddenHands",
    "privateLog",
    "gameState",
    "randomWords",
    "seed",
}


@dataclass(frozen=True)
class PublicPlayer:
    player_id: str
    team_id: str
    seat_index: int
    card_count: int


@dataclass(frozen=True)
class PublicRequest:
    requester_id: str
    target_id: str
    card_id: str
    outcome: str


@dataclass(frozen=True)
class AuthorizedObservation:
    player_id: str
    game_id: str
    revision: int
    phase_id: int
    phase_kind: str
    own_hand: tuple[str, ...]
    players: tuple[PublicPlayer, ...]
    scores: dict[str, int]
    awarded_sets: tuple[tuple[int, str], ...]
    latest_request: PublicRequest | None
    current_public_event: dict[str, Any] | None
    legal_actions: dict[str, Any]
    phase: dict[str, Any]
    now_ms: int
    remaining_ms: int
    final_hands: tuple[dict[str, Any], ...] | None = None

    def card_counts(self) -> tuple[int, ...]:
        by_id = {player.player_id: player.card_count for player in self.players}
        return tuple(by_id[player_id] for player_id in SEAT_IDS)

    def resolved_mask(self) -> tuple[bool, ...]:
        awarded = {set_id for set_id, _team in self.awarded_sets}
        return tuple(set_id_of(card_id) in awarded for card_id in CARD_IDS)

    def own_hand_mask(self) -> tuple[bool, ...]:
        held = set(self.own_hand)
        return tuple(card_id in held for card_id in CARD_IDS)

    def eligible_to_act(self) -> bool:
        return self.legal_actions.get("kind") not in (None, "none")


def _require_mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ContractError(f"{label} must be an object")
    return value


def _reject_privileged(payload: dict[str, Any], label: str) -> None:
    leaked = PRIVILEGED_KEYS.intersection(payload)
    if leaked:
        raise ContractError(f"{label} contains privileged keys: {sorted(leaked)}")


def parse_observation(payload: dict[str, Any], now_ms: int = 0) -> AuthorizedObservation:
    data = _require_mapping(payload, "observation")
    _reject_privileged(data, "observation")
    player_id = data.get("playerId")
    if not is_player_id(player_id):
        raise ContractError(f"unsupported player identifier: {player_id!r}")
    public = _require_mapping(data.get("public"), "public")
    _reject_privileged(public, "public")
    own_hand = data.get("ownHand")
    if not isinstance(own_hand, list) or any(not is_card_id(card) for card in own_hand):
        raise ContractError("ownHand must be a list of canonical card identifiers")
    if len(set(own_hand)) != len(own_hand):
        raise ContractError("ownHand contains duplicate cards")
    players_raw = public.get("players")
    if not isinstance(players_raw, list) or len(players_raw) != PLAYER_COUNT:
        raise ContractError("public.players must contain six seats")
    players: list[PublicPlayer] = []
    seen: set[str] = set()
    for entry in players_raw:
        player = _require_mapping(entry, "player")
        pid = player.get("playerId")
        if not is_player_id(pid) or pid in seen:
            raise ContractError("public players must use unique canonical seat identifiers")
        if player.get("teamId") != team_of(str(pid)):
            raise ContractError("player team does not match canonical seating")
        count = player.get("cardCount")
        if not isinstance(count, int) or count < 0 or count > 54:
            raise ContractError("cardCount must be an integer between 0 and 54")
        seat_index = player.get("seatIndex")
        if seat_index != SEAT_IDS.index(str(pid)):
            raise ContractError("seatIndex does not match canonical seating")
        seen.add(str(pid))
        players.append(
            PublicPlayer(
                player_id=str(pid),
                team_id=str(player["teamId"]),
                seat_index=int(seat_index),
                card_count=count,
            )
        )
    phase = _require_mapping(public.get("phase"), "phase")
    phase_kind = phase.get("kind")
    if phase_kind not in PHASES:
        raise ContractError(f"unsupported phase: {phase_kind!r}")
    scores = public.get("scores")
    if not isinstance(scores, dict) or set(scores) != {"A", "B"}:
        raise ContractError("scores must contain teams A and B")
    awarded_raw = public.get("awardedSets")
    if not isinstance(awarded_raw, list):
        raise ContractError("awardedSets must be a list")
    awarded: list[tuple[int, str]] = []
    for award in awarded_raw:
        item = _require_mapping(award, "award")
        if not is_set_id(item.get("setId")) or item.get("winningTeamId") not in ("A", "B"):
            raise ContractError("awarded set is malformed")
        awarded.append((int(item["setId"]), str(item["winningTeamId"])))
    latest = public.get("latestRequest")
    latest_request = None
    if latest is not None:
        request = _require_mapping(latest, "latestRequest")
        if (
            not is_player_id(request.get("requesterId"))
            or not is_player_id(request.get("targetId"))
            or not is_card_id(request.get("cardId"))
            or request.get("outcome") not in ("success", "failure")
        ):
            raise ContractError("latestRequest is malformed")
        latest_request = PublicRequest(
            requester_id=str(request["requesterId"]),
            target_id=str(request["targetId"]),
            card_id=str(request["cardId"]),
            outcome=str(request["outcome"]),
        )
    legal = _require_mapping(data.get("legalActions"), "legalActions")
    legal_kind = legal.get("kind")
    if legal_kind not in (
        None,
        "none",
        "question",
        "set_selection",
        "assignment",
        "teammate_selection",
        "endgame_idle",
        "voting",
    ):
        raise ContractError(f"unsupported legal action kind: {legal_kind!r}")
    current_event = public.get("currentPublicEvent")
    if current_event is not None:
        _require_mapping(current_event, "currentPublicEvent")
    final_hands = public.get("finalHands")
    if phase_kind != "finished" and final_hands is not None:
        raise ContractError("finalHands must be null before the game finishes")
    observation = AuthorizedObservation(
        player_id=str(player_id),
        game_id=str(public.get("gameId", "")),
        revision=int(public.get("revision", -1)),
        phase_id=int(public.get("phaseId", -1)),
        phase_kind=str(phase_kind),
        own_hand=tuple(own_hand),
        players=tuple(players),
        scores={"A": int(scores["A"]), "B": int(scores["B"])},
        awarded_sets=tuple(awarded),
        latest_request=latest_request,
        current_public_event=current_event,
        legal_actions=legal,
        phase=phase,
        now_ms=now_ms,
        remaining_ms=_remaining_ms(phase, now_ms),
        final_hands=tuple(final_hands) if isinstance(final_hands, list) else None,
    )
    if observation.revision < 0 or observation.phase_id < 0:
        raise ContractError("revision and phaseId must be nonnegative")
    own_count = next(
        player.card_count for player in observation.players if player.player_id == player_id
    )
    if own_count != len(observation.own_hand):
        raise ContractError("ownHand length must match the observer card count")
    return observation


def _remaining_ms(phase: dict[str, Any], now_ms: int) -> int:
    deadline = phase.get("deadline")
    if not isinstance(deadline, dict):
        return 0
    expires = deadline.get("expiresAtMs")
    if not isinstance(expires, int):
        return 0
    return max(0, expires - now_ms)
