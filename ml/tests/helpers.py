from __future__ import annotations

from literature_ai.contracts.catalog import CARD_IDS
from literature_ai.contracts.seats import SEAT_IDS


def make_players(counts: dict[str, int] | None = None) -> list[dict[str, object]]:
    resolved = counts or {player_id: 9 for player_id in SEAT_IDS}
    return [
        {
            "playerId": player_id,
            "teamId": "A" if player_id.startswith("A") else "B",
            "seatIndex": index,
            "cardCount": resolved[player_id],
        }
        for index, player_id in enumerate(SEAT_IDS)
    ]


def make_observation(
    player_id: str = "A1",
    own_hand: list[str] | None = None,
    phase_kind: str = "question",
    legal: dict | None = None,
    latest_request: dict | None = None,
    current_event: dict | None = None,
    revision: int = 1,
    awarded: list[dict] | None = None,
    counts: dict[str, int] | None = None,
    scores: dict[str, int] | None = None,
) -> dict:
    hand = own_hand if own_hand is not None else list(CARD_IDS[:9])
    player_counts = counts or {seat: 9 for seat in SEAT_IDS}
    player_counts[player_id] = len(hand)
    phase: dict[str, object] = {"kind": phase_kind, "phaseId": revision}
    if phase_kind == "question":
        phase.update(
            {
                "activePlayerId": player_id,
                "deadline": {"startsAtMs": 0, "expiresAtMs": 30_000},
            }
        )
        legal_actions = legal or {
            "kind": "question",
            "requests": [{"cardId": "S:3", "targetId": "B1"}],
            "canStartDeclaration": True,
        }
    elif phase_kind == "finished":
        phase["winningTeamId"] = "A"
        legal_actions = legal or {"kind": "none"}
    else:
        phase["deadline"] = {"startsAtMs": 0, "expiresAtMs": 30_000}
        legal_actions = legal or {"kind": "none"}
    return {
        "playerId": player_id,
        "public": {
            "gameId": "g1",
            "revision": revision,
            "phaseId": revision,
            "phase": phase,
            "players": make_players(player_counts),
            "scores": scores or {"A": 0, "B": 0},
            "awardedSets": awarded or [],
            "latestRequest": latest_request,
            "currentPublicEvent": current_event,
            "finalHands": None,
        },
        "ownHand": hand,
        "legalActions": legal_actions,
    }
