from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from literature_ai.contracts.catalog import CARD_COUNT, SET_COUNT
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.seats import PLAYER_COUNT
from literature_ai.contracts.version import FEATURE_SCHEMA_VERSION

FEATURE_COUNT = 12
FEATURE_NAMES = (
    "expected_cards",
    "possession_probability",
    "near_completion_probability",
    "expected_teammate_cards",
    "expected_opponent_cards",
    "recent_request_frequency",
    "consecutive_acquisition_progress",
    "set_inactivity",
    "ownership_uncertainty",
    "acquisition_potential",
    "team_completion_probability",
    "declaration_feasibility",
)


@dataclass
class BeliefOutput:
    ownership: np.ndarray
    constraints: np.ndarray
    set_beliefs: np.ndarray
    set_available: np.ndarray
    resolved_mask: np.ndarray
    relational: tuple[dict[str, object], ...]
    contradictions: tuple[str, ...]

    def validate(self) -> None:
        if self.ownership.shape != (CARD_COUNT, PLAYER_COUNT):
            raise ContractError("ownership beliefs must have shape [54, 6]")
        if self.constraints.shape != (CARD_COUNT, PLAYER_COUNT):
            raise ContractError("constraint matrix must have shape [54, 6]")
        if self.set_beliefs.shape != (SET_COUNT, 3):
            raise ContractError("set beliefs must have shape [9, 3]")
        if not np.isfinite(self.ownership).all():
            raise ContractError("ownership beliefs must be finite")


@dataclass
class StrategicFeatures:
    schema_version: int
    values: np.ndarray
    available: np.ndarray

    def validate(self) -> None:
        if self.schema_version != FEATURE_SCHEMA_VERSION:
            raise ContractError("unsupported feature schema version")
        if self.values.shape != (PLAYER_COUNT, SET_COUNT, FEATURE_COUNT):
            raise ContractError("strategic features must have shape [6, 9, 12]")
        if self.available.shape != self.values.shape:
            raise ContractError("feature availability mask shape mismatch")
        if not np.isfinite(self.values).all():
            raise ContractError("strategic features must be finite")
