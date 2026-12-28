from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from literature_ai.contracts.catalog import CARD_COUNT, is_card_id
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.events import ObservedEvent, event_from_mapping
from literature_ai.contracts.observation import parse_observation
from literature_ai.contracts.seats import PLAYER_COUNT
from literature_ai.contracts.version import RULESET_ID, RULESET_VERSION

DATASET_SCHEMA_VERSION = 1
TRAINING_VIEW_SCHEMA = "literature-training-view/2"


@dataclass
class SupervisedExample:
    game_id: str
    observation_index: int
    observation: dict[str, Any]
    history: list[ObservedEvent]
    difficulty: int
    constraints: np.ndarray
    true_owners: np.ndarray
    unresolved_mask: np.ndarray
    unknown_owner_mask: np.ndarray
    ruleset_id: str
    ruleset_version: str
    schema_version: int
    deal_group_id: str | None = None

    def validate(self) -> None:
        parse_observation(self.observation)
        if self.schema_version != DATASET_SCHEMA_VERSION:
            raise ContractError("unsupported dataset schema version")
        if self.ruleset_id != RULESET_ID or self.ruleset_version != RULESET_VERSION:
            raise ContractError("dataset ruleset does not match the engine ruleset")
        if self.constraints.shape != (CARD_COUNT, PLAYER_COUNT):
            raise ContractError("constraint matrix must have shape [54, 6]")
        if self.true_owners.shape != (CARD_COUNT,):
            raise ContractError("true owner labels must have length 54")
        if self.unresolved_mask.shape != (CARD_COUNT,):
            raise ContractError("unresolved mask must have length 54")
        if self.unknown_owner_mask.shape != (CARD_COUNT,):
            raise ContractError("unknown-owner mask must have length 54")
        if any(not is_card_id(card) for card in self.observation.get("ownHand", [])):
            raise ContractError("observation contains unsupported cards")


@dataclass
class ImitationExample:
    game_id: str
    observation_index: int
    observation: dict[str, Any]
    history: list[ObservedEvent]
    difficulty: int
    candidates: list[dict[str, Any]]
    selected_index: int
    ruleset_id: str
    ruleset_version: str
    schema_version: int
    forgotten_request: bool = False
    deal_group_id: str | None = None
    now_ms: int = 0
    seat_id: str | None = None
    sample_seed: int | None = None

    def validate(self) -> None:
        observation = parse_observation(self.observation, now_ms=self.now_ms)
        if self.schema_version != DATASET_SCHEMA_VERSION:
            raise ContractError("unsupported dataset schema version")
        if self.ruleset_id != RULESET_ID or self.ruleset_version != RULESET_VERSION:
            raise ContractError("dataset ruleset does not match the engine ruleset")
        if not self.candidates:
            raise ContractError("imitation example requires legal candidates")
        if self.selected_index < 0 or self.selected_index >= len(self.candidates):
            raise ContractError("selected demonstration action is out of range")
        leaked = {"hands", "trueOwners", "hiddenHands"}.intersection(self.observation)
        if leaked:
            raise ContractError("imitation observation contains privileged keys")
        if self.difficulty < 0 or self.difficulty > 100:
            raise ContractError("demonstration difficulty must be between 0 and 100")
        if self.seat_id is not None and self.seat_id != observation.player_id:
            raise ContractError("demonstration seat does not match the authorized observation")
        previous = -1
        for event in self.history:
            event.validate()
            if event.observation_index < previous:
                raise ContractError("demonstration history is not in original event order")
            previous = event.observation_index
            if event.observation_index > self.observation_index:
                raise ContractError("demonstration history contains a future event")


def example_from_mapping(payload: dict[str, Any]) -> SupervisedExample:
    version = payload.get("schemaVersion", DATASET_SCHEMA_VERSION)
    if version != DATASET_SCHEMA_VERSION:
        raise ContractError(
            "Python schema version 1 is not the training intake; use literature-training-view/2"
        )
    history = [
        event_from_mapping(item, int(item.get("observationIndex", index)))
        for index, item in enumerate(payload.get("history", []))
    ]
    example = SupervisedExample(
        game_id=str(payload["gameId"]),
        observation_index=int(payload["observationIndex"]),
        observation=payload["observation"],
        history=history,
        difficulty=int(payload["difficulty"]),
        constraints=np.asarray(payload["constraints"], dtype=np.int8),
        true_owners=np.asarray(payload["trueOwners"], dtype=np.int16),
        unresolved_mask=np.asarray(payload["unresolvedMask"], dtype=bool),
        unknown_owner_mask=np.asarray(payload["unknownOwnerMask"], dtype=bool),
        ruleset_id=str(payload.get("rulesetId", RULESET_ID)),
        ruleset_version=str(payload.get("rulesetVersion", RULESET_VERSION)),
        schema_version=int(payload.get("schemaVersion", DATASET_SCHEMA_VERSION)),
        deal_group_id=payload.get("dealGroupId"),
    )
    example.validate()
    return example


def imitation_from_mapping(payload: dict[str, Any]) -> ImitationExample:
    version = payload.get("schemaVersion", DATASET_SCHEMA_VERSION)
    if version != DATASET_SCHEMA_VERSION:
        raise ContractError(
            "Python schema version 1 is not the training intake; use literature-training-view/2"
        )
    history = [
        event_from_mapping(item, int(item.get("observationIndex", index)))
        for index, item in enumerate(payload.get("history", []))
    ]
    example = ImitationExample(
        game_id=str(payload["gameId"]),
        observation_index=int(payload["observationIndex"]),
        observation=payload["observation"],
        history=history,
        difficulty=int(payload["difficulty"]),
        candidates=list(payload["candidates"]),
        selected_index=int(payload["selectedIndex"]),
        ruleset_id=str(payload.get("rulesetId", RULESET_ID)),
        ruleset_version=str(payload.get("rulesetVersion", RULESET_VERSION)),
        schema_version=int(payload.get("schemaVersion", DATASET_SCHEMA_VERSION)),
        forgotten_request=bool(payload.get("forgottenRequest", False)),
        deal_group_id=payload.get("dealGroupId"),
        now_ms=int(payload.get("nowMs", 0)),
        seat_id=payload.get("seatId"),
        sample_seed=None if payload.get("sampleSeed") is None else int(payload["sampleSeed"]),
    )
    example.validate()
    return example
