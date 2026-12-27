from __future__ import annotations

from dataclasses import dataclass

from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.version import MEMORY_SCHEMA_VERSION


@dataclass(frozen=True)
class MemoryConfig:
    schema_version: int = MEMORY_SCHEMA_VERSION
    saturation_enabled: bool = False
    capacity_anchors: tuple[tuple[int, int | None], ...] = (
        (0, 8),
        (25, 16),
        (50, 32),
        (75, 64),
        (99, 256),
        (100, None),
    )
    epsilon: float = 1e-6
    reinforcement_cap: float = 3.0

    def validate(self) -> None:
        if self.schema_version != MEMORY_SCHEMA_VERSION:
            raise ContractError("unsupported memory schema version")

    def capacity_for(self, rating: int) -> int | None:
        if rating < 0 or rating > 100:
            raise ContractError("difficulty rating must be between 0 and 100")
        if rating == 100:
            return None
        anchors = list(self.capacity_anchors)
        for index, (anchor_rating, capacity) in enumerate(anchors):
            if rating == anchor_rating:
                return capacity
            if rating < anchor_rating:
                prev_rating, prev_capacity = anchors[index - 1]
                if prev_capacity is None or capacity is None:
                    return capacity
                span = anchor_rating - prev_rating
                mix = (rating - prev_rating) / span
                return int(round(prev_capacity + mix * (capacity - prev_capacity)))
        return anchors[-2][1]


@dataclass(frozen=True)
class DifficultyConfig:
    rating: int

    def validate(self) -> None:
        if not isinstance(self.rating, int) or self.rating < 0 or self.rating > 100:
            raise ContractError("difficulty rating must be an integer from 0 to 100")

    @property
    def normalized(self) -> float:
        return self.rating / 100.0

    @property
    def retains_complete_history(self) -> bool:
        return self.rating == 100
