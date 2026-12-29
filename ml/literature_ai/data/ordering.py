"""The order of records within an epoch, the same for streamed and in-memory data."""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EpochOrder:
    """How to order one epoch. A buffer of 0 or 1 keeps the stored order."""

    seed: int
    epoch: int
    buffer: int

    def generator(self, purpose: str) -> random.Random:
        return random.Random(f"{purpose}:{self.seed}:{self.epoch}")


def shuffled_order(count: int, order: EpochOrder | None) -> np.ndarray:
    """The input position to emit at each step, for a shuffle buffer of fixed size.

    Every position appears exactly once, and position `p` is never needed before
    `p - buffer` others have been emitted.
    """
    if order is None or order.buffer <= 1:
        return np.arange(count, dtype=np.int32)
    generator = order.generator("shuffle")
    size = min(order.buffer, count)
    window = list(range(size))
    emitted = np.empty(count, dtype=np.int32)
    pick = generator.random
    for position in range(size, count):
        place = int(pick() * size)
        emitted[position - size] = window[place]
        window[place] = position
    generator.shuffle(window)
    emitted[count - size :] = window
    return emitted


def batches_of(
    records: Sequence[Any], batch_size: int, order: EpochOrder | None = None, skip: int = 0
) -> Iterator[list[Any]]:
    """Batches of records that are in memory."""
    positions = shuffled_order(len(records), order)
    for start in range(skip * batch_size, len(positions), batch_size):
        yield [records[position] for position in positions[start : start + batch_size].tolist()]


def batch_count(records: int, batch_size: int) -> int:
    return -(-records // batch_size)
