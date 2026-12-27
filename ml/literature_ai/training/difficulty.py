from __future__ import annotations

import math
import random
from dataclasses import dataclass

from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.seats import SEAT_IDS
from literature_ai.training.config import TrainingConfig
from literature_ai.training.population import OpponentSpec

# Precedence is not specified in the approved dataset or training drafts.
# Training uses this explicit order and records it in experiment metadata:
# 1. explicit per-seat overrides
# 2. opponent-specific ratings
# 3. curriculum overrides
# 4. configured weighted distributions
# 5. default fixed difficulty
DIFFICULTY_PRECEDENCE = (
    "per_seat_override",
    "opponent_spec",
    "curriculum",
    "distribution",
    "fixed_default",
)


@dataclass
class DifficultySampler:
    rng: random.Random
    draws: int = 0

    def sample_distribution(self, distribution: dict[str, float]) -> int:
        if not distribution:
            raise ContractError("difficulty distribution is empty")
        items = []
        total = 0.0
        for key, weight in distribution.items():
            rating = int(key)
            if rating < 0 or rating > 100:
                raise ContractError("difficulty distribution keys must be ratings 0-100")
            if not math.isfinite(weight) or weight < 0.0:
                raise ContractError(
                    "difficulty distribution weights must be finite and nonnegative"
                )
            items.append((rating, weight))
            total += weight
        if total <= 0.0:
            raise ContractError("difficulty distribution has no positive probability")
        if abs(total - 1.0) > 1e-6:
            raise ContractError("difficulty distribution weights must sum to 1")
        draw = self.rng.random() * total
        cumulative = 0.0
        self.draws += 1
        for rating, weight in items:
            cumulative += weight
            if draw <= cumulative:
                return rating
        return items[-1][0]

    def state(self) -> dict[str, object]:
        return {"python": self.rng.getstate(), "draws": self.draws}

    def restore(self, payload: dict[str, object]) -> None:
        self.rng.setstate(payload["python"])  # type: ignore[arg-type]
        self.draws = int(payload.get("draws", 0))


def resolve_seat_difficulty(
    seat_id: str,
    config: TrainingConfig,
    spec: OpponentSpec | None,
    sampler: DifficultySampler,
    curriculum_difficulty: int | None = None,
) -> int:
    if seat_id not in SEAT_IDS:
        raise ContractError(f"unknown seat: {seat_id}")
    if seat_id in config.difficulty_by_seat:
        return int(config.difficulty_by_seat[seat_id])
    if spec is not None and spec.kind != "current":
        return int(spec.difficulty)
    if curriculum_difficulty is not None:
        if curriculum_difficulty < 0 or curriculum_difficulty > 100:
            raise ContractError("curriculum difficulty must be between 0 and 100")
        return curriculum_difficulty
    if config.difficulty_distribution:
        return sampler.sample_distribution(config.difficulty_distribution)
    return config.difficulty


def assign_match_difficulties(
    config: TrainingConfig,
    assignment: dict[str, OpponentSpec],
    sampler: DifficultySampler,
    curriculum_difficulty: int | None = None,
) -> dict[str, int]:
    return {
        seat: resolve_seat_difficulty(
            seat,
            config,
            assignment.get(seat),
            sampler,
            curriculum_difficulty,
        )
        for seat in SEAT_IDS
    }
