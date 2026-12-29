from __future__ import annotations

import random
from typing import Any

from literature_ai.contracts.catalog import CARD_IDS, cards_in_set
from literature_ai.data.training_view import parse_training_view


def make_training_view(
    game_id: str = "g-train",
    deal_group_id: str | None = None,
    *,
    split: str = "train",
    outcome: str = "win",
    truncated: bool = False,
    include_private: bool = True,
) -> dict:
    owners = [1] * 54
    unknown = [True] * 54
    for index in range(9):
        owners[index] = 0
        unknown[index] = False
    private_history = []
    if include_private:
        private_history = [
            {
                "eventsAgo": 4,
                "missingLater": 0,
                "requestsAgo": 1,
                "event": {"kind": "initial_hand", "cards": list(CARD_IDS[:9])},
            },
            {
                "eventsAgo": 2,
                "missingLater": 0,
                "requestsAgo": 0,
                "event": {
                    "kind": "own_ballot",
                    "purpose": "turn",
                    "round": 1,
                    "candidate": 2,
                },
                "context": {"purpose": "turn", "round": 1},
            },
            {
                "eventsAgo": 1,
                "missingLater": 0,
                "requestsAgo": 0,
                "event": {
                    "kind": "own_declaration",
                    "setId": 1,
                    "assignments": [{"cardId": card_id, "owner": 0} for card_id in CARD_IDS[:6]],
                },
                "context": {"setId": 1},
            },
        ]
    payload = {
        "schemaVersion": "literature-training-view/3",
        "datasetSchema": "literature-dataset/2",
        "gameId": game_id,
        "dealGroupId": deal_group_id or game_id,
        "split": split,
        "provenance": "natural",
        "termination": "truncated" if truncated else "finished",
        "truncated": truncated,
        "decisionId": f"{game_id}-d0",
        "input": {
            "difficulty": 100,
            "remainingMs": 12_000,
            "ownHand": list(CARD_IDS[:9]),
            "legalActions": {
                "kind": "question",
                "requests": [
                    {"cardId": "C:2", "target": 1},
                    {"cardId": "C:3", "target": 3},
                ],
                "canStartDeclaration": False,
            },
            "table": {
                "phase": {"kind": "question", "activeSeat": 0},
                "cardCounts": [9, 9, 9, 9, 9, 9],
                "scores": {"own": 0, "opponent": 0},
                "awardedSets": [],
                "latestRequest": None,
            },
            "history": [
                {
                    "eventsAgo": 3,
                    "msAgo": 800,
                    "missingLater": 0,
                    "requestsAgo": 0,
                    "event": {"kind": "game_started", "activeSeat": 0},
                    "cardCountChanges": [0, 0, 0, 0, 0, 0],
                }
            ],
            "privateHistory": private_history,
            "pacing": {"known": True, "events": 3},
        },
        "targets": {
            "gameId": game_id,
            "action": {"type": "REQUEST_CARD", "cardId": "C:2", "target": 1},
            "actionProbability": 1.0,
            "owners": owners,
            "unknownMask": unknown,
            "outcome": "censored" if truncated else outcome,
        },
        "metadata": {
            "policyId": "heuristic-balanced/1/4c55be1d",
            "decisionSource": "policy",
            "disposition": "ACT",
            "informationRegime": "authorized",
            "eligibility": {
                "ownership": True,
                "imitation": True,
                "value": not truncated,
            },
        },
    }
    parse_training_view(payload)
    return payload


def random_view(rng: random.Random, game: str = "g", split: str = "train") -> dict[str, Any]:
    """A consistent random table: resolved sets, empty seats and all owners."""
    payload = make_training_view(game, split=split, include_private=False)
    awarded = rng.sample(range(1, 10), rng.randint(0, 7))
    resolved = {card for set_id in awarded for card in cards_in_set(set_id)}
    holders = [0, *rng.sample(range(1, 6), rng.randint(1, 5))]
    owners = [None if card in resolved else rng.choice(holders) for card in CARD_IDS]
    table = payload["input"]["table"]
    table["cardCounts"] = [owners.count(seat) for seat in range(6)]
    table["awardedSets"] = [{"setId": set_id, "winner": "own"} for set_id in awarded]
    payload["input"]["ownHand"] = [
        card for card, owner in zip(CARD_IDS, owners, strict=True) if owner == 0
    ]
    payload["targets"]["owners"] = owners
    payload["targets"]["unknownMask"] = [owner not in (None, 0) for owner in owners]
    return payload
