from __future__ import annotations

import numpy as np

from literature_ai.contracts.memory import MemoryConfig
from literature_ai.reasoning.joint import OPPONENT_TEAM

# Experimental AI.md multipliers. Applied only when saturation is explicitly enabled.
SATURATION_UNKNOWN = 1.0
SATURATION_HIGH = 2.0
SATURATION_VERY_HIGH = 3.0
SATURATION_PROVEN = 5.0


def saturation_multipliers(
    set_beliefs: np.ndarray,
    set_available: np.ndarray,
    config: MemoryConfig,
    rating: int,
) -> dict[int, float]:
    """Return per-set forgetting multipliers. Unknown joint confidence stays at 1.0."""
    multipliers = {set_id: SATURATION_UNKNOWN for set_id in range(1, 10)}
    if rating >= 100 or not config.saturation_enabled:
        return multipliers
    for set_id in range(1, 10):
        index = set_id - 1
        if not bool(set_available[index]):
            continue
        opponent_mass = float(set_beliefs[index, OPPONENT_TEAM])
        if opponent_mass >= 0.999:
            multipliers[set_id] = SATURATION_PROVEN
        elif opponent_mass >= 0.99:
            multipliers[set_id] = SATURATION_VERY_HIGH
        elif opponent_mass >= 0.95:
            multipliers[set_id] = SATURATION_HIGH
    return multipliers
