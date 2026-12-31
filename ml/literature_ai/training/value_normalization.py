"""The scale on which the critic learns.

Rewards reach several hundred, so returns do too. The critic can predict them as they
are (`none`), divided by a fixed `valueScale` (`fixed`), or relative to the mean and
spread of recent returns (`running`). Only the critic's targets change. Rewards,
advantages, bootstrap values and returns always stay in reward units, and the network
has the same parameters in every mode.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from literature_ai.contracts.errors import ContractError

VALUE_NORMALIZATIONS = ("none", "fixed", "running")
# Weight of the past in the running statistics, for each update.
RUNNING_DECAY = 0.95
SMALLEST_SPREAD = 1e-2


class ValueNormalizer:
    def __init__(self, mode: str = "none", scale: float = 1.0) -> None:
        if mode not in VALUE_NORMALIZATIONS:
            raise ContractError(f"valueNormalization must be one of {VALUE_NORMALIZATIONS}")
        self.mode = mode
        self.scale = scale if mode == "fixed" else 1.0
        self._weight = self._mean = self._square = 0.0

    @property
    def center(self) -> float:
        return self._mean / self._weight if self._weight else 0.0

    @property
    def spread(self) -> float:
        if self.mode != "running" or not self._weight:
            return self.scale
        variance = self._square / self._weight - self.center**2
        return max(math.sqrt(max(variance, 0.0)), SMALLEST_SPREAD)

    def denormalize(self, value: float) -> float:
        """A prediction of the critic in reward units."""
        return value if self.mode == "none" else value * self.spread + self.center

    def normalize(self, returns: np.ndarray) -> np.ndarray:
        """Returns as the critic should predict them."""
        return returns if self.mode == "none" else (returns - self.center) / self.spread

    def update(self, returns: np.ndarray) -> None:
        """Take in the returns of an update, after its advantages were computed."""
        if self.mode != "running" or returns.size == 0:
            return
        if not np.isfinite(returns).all():
            raise ContractError("nonfinite returns cannot be used for value normalization")
        kept, added = RUNNING_DECAY, 1.0 - RUNNING_DECAY
        self._weight = kept * self._weight + added
        self._mean = kept * self._mean + added * float(returns.mean())
        self._square = kept * self._square + added * float(np.square(returns).mean())

    def state(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "scale": self.scale,
            "weight": self._weight,
            "mean": self._mean,
            "square": self._square,
        }

    def restore(self, saved: dict[str, Any]) -> None:
        """Continue with a critic that was trained on this scale, and on no other."""
        if saved["mode"] != self.mode or saved["scale"] != self.scale:
            raise ContractError(
                f"the critic was trained with valueNormalization {saved['mode']} "
                f"(scale {saved['scale']:g}), not {self.mode} (scale {self.scale:g})"
            )
        self._weight = float(saved["weight"])
        self._mean = float(saved["mean"])
        self._square = float(saved["square"])
