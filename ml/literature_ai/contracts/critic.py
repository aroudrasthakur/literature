from __future__ import annotations

from dataclasses import dataclass

from literature_ai.contracts.catalog import CARD_COUNT, require_card_id
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.seats import PLAYER_COUNT, SEAT_IDS, require_player_id

PRIVILEGED_CRITIC_FIELDS = (
    "hands",
    "true_owners",
    "scores",
    "card_counts",
    "phase_kind",
    "acting_seat",
)


@dataclass(frozen=True)
class CriticInput:
    acting_seat: str
    phase_kind: str
    scores: tuple[int, int]
    card_counts: tuple[int, ...]
    hands: tuple[tuple[str, ...], ...]
    true_owners: tuple[int, ...]
    difficulty: float

    def validate(self) -> None:
        require_player_id(self.acting_seat)
        if len(self.card_counts) != PLAYER_COUNT:
            raise ContractError("critic card counts must have length 6")
        if len(self.hands) != PLAYER_COUNT:
            raise ContractError("critic hands must have length 6")
        if len(self.true_owners) != CARD_COUNT:
            raise ContractError("critic true owners must have length 54")
        for hand in self.hands:
            for card_id in hand:
                require_card_id(card_id)
        for owner in self.true_owners:
            if owner < -1 or owner >= PLAYER_COUNT:
                raise ContractError("critic owner index is out of range")
        if self.acting_seat not in SEAT_IDS:
            raise ContractError("critic acting seat is unsupported")
