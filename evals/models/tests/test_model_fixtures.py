from __future__ import annotations

import json
from pathlib import Path

from literature_ai.contracts.catalog import card_index, set_id_of
from literature_ai.contracts.events import ObservedEvent
from literature_ai.contracts.observation import parse_observation
from literature_ai.contracts.seats import seat_index
from literature_ai.reasoning.constraints import CONFIRMED
from literature_ai.reasoning.deduction import deduce_constraints
from tests.helpers import make_observation

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _event_from_fixture(payload: dict) -> ObservedEvent:
    event = payload["event"]
    return ObservedEvent(
        event_id="fixture",
        observed_revision=1,
        observation_index=0,
        event_type="request",
        card_id=event["cardId"],
        set_id=set_id_of(event["cardId"]),
        requester_id=event["requesterId"],
        target_id=event["targetId"],
        actor_id=event["requesterId"],
        request_succeeded=event["success"],
        observed_turn_id="t1",
    )


def test_failed_request_fixture() -> None:
    payload = _load("failed_request.json")
    observation = parse_observation(make_observation(own_hand=payload["ownHand"]))
    constraints = deduce_constraints(
        observation,
        [_event_from_fixture(payload)],
        forgotten_request=payload["forgottenRequest"],
    )
    card = card_index(payload["expect"]["cardId"])
    for player_id in payload["expect"]["notConfirmed"]:
        assert constraints.matrix[card, seat_index(player_id)] != CONFIRMED


def test_successful_transfer_fixture() -> None:
    payload = _load("successful_transfer.json")
    observation = parse_observation(make_observation(own_hand=payload["ownHand"]))
    constraints = deduce_constraints(
        observation,
        [_event_from_fixture(payload)],
        forgotten_request=payload["forgottenRequest"],
    )
    card = card_index(payload["expect"]["cardId"])
    owner = seat_index(payload["expect"]["confirmedOwner"])
    assert constraints.matrix[card, owner] == CONFIRMED
