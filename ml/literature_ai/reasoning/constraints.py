from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from literature_ai.contracts.catalog import CARD_COUNT
from literature_ai.contracts.seats import PLAYER_COUNT

IMPOSSIBLE = 0
POSSIBLE = 1
CONFIRMED = 2


@dataclass
class ConstraintState:
    matrix: np.ndarray
    resolved_mask: np.ndarray
    own_hand_mask: np.ndarray
    card_counts: np.ndarray
    relational: list[dict[str, object]]
    evidence_ids: list[str]
    contradictions: list[str]
    request_history_complete: bool

    def copy(self) -> ConstraintState:
        return ConstraintState(
            matrix=self.matrix.copy(),
            resolved_mask=self.resolved_mask.copy(),
            own_hand_mask=self.own_hand_mask.copy(),
            card_counts=self.card_counts.copy(),
            relational=[dict(item) for item in self.relational],
            evidence_ids=list(self.evidence_ids),
            contradictions=list(self.contradictions),
            request_history_complete=self.request_history_complete,
        )


def empty_constraints() -> ConstraintState:
    return ConstraintState(
        matrix=np.full((CARD_COUNT, PLAYER_COUNT), POSSIBLE, dtype=np.int8),
        resolved_mask=np.zeros(CARD_COUNT, dtype=bool),
        own_hand_mask=np.zeros(CARD_COUNT, dtype=bool),
        card_counts=np.zeros(PLAYER_COUNT, dtype=np.int16),
        relational=[],
        evidence_ids=[],
        contradictions=[],
        request_history_complete=True,
    )


def confirm_owner(state: ConstraintState, card_index: int, owner: int) -> None:
    if state.resolved_mask[card_index]:
        return
    current = state.matrix[card_index]
    if current[owner] == IMPOSSIBLE:
        state.contradictions.append(f"card {card_index} cannot be confirmed for seat {owner}")
        return
    if CONFIRMED in current and int(np.argmax(current == CONFIRMED)) != owner:
        state.contradictions.append(f"card {card_index} has conflicting confirmed owners")
        return
    state.matrix[card_index, :] = IMPOSSIBLE
    state.matrix[card_index, owner] = CONFIRMED


def mark_impossible(state: ConstraintState, card_index: int, owner: int) -> None:
    if state.resolved_mask[card_index]:
        return
    if state.matrix[card_index, owner] == CONFIRMED:
        state.contradictions.append(
            f"card {card_index} is confirmed and impossible for seat {owner}"
        )
        return
    state.matrix[card_index, owner] = IMPOSSIBLE
    possible = np.flatnonzero(state.matrix[card_index] != IMPOSSIBLE)
    if possible.size == 0:
        state.contradictions.append(f"card {card_index} has no possible owner")
    elif possible.size == 1:
        owner = int(possible[0])
        if state.card_counts[owner] == 0:
            state.contradictions.append(
                f"card {card_index} cannot be confirmed for empty seat {owner}"
            )
            return
        confirm_owner(state, card_index, owner)
