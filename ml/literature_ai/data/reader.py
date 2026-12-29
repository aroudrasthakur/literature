"""Reads shards in worker processes and hands the results back in order.

Work is split into tasks. Task results arrive in the order the tasks were given,
whatever the number of workers, so the worker count never changes the data.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from literature_ai.contracts.errors import ContractError
from literature_ai.data.dataset import (
    Shard,
    ShardLines,
    _imitation_eligible,
    _ownership_eligible,
    _ViewValidationState,
    parse_line,
    read_views,
)
from literature_ai.data.encoding import EncodedView, encode_payload

SPLIT_CODES = {"train": 0, "validation": 1, "test": 2}
OBJECTIVES = {"ownership": 1, "imitation": 2}


@dataclass(frozen=True)
class ScanTask:
    """Validate every record of a shard, and describe them without keeping them."""

    shard: Shard


@dataclass(frozen=True)
class ReadTask:
    """Encode some rows of a shard that has been scanned before."""

    shard: Shard
    stamp: tuple[int, int]
    rows: np.ndarray
    split: str
    objective: str
    # The last task of a shard also reads the rest of it and checks the checksum.
    finish: bool


@dataclass
class ShardScan:
    sha256: str
    stamp: tuple[int, int]
    games: list[str]
    game_splits: list[str]
    game_deals: list[str]
    deals: dict[str, str]
    deal_names: list[str]
    # One value per record.
    game_codes: np.ndarray
    deal_codes: np.ndarray
    splits: np.ndarray
    objectives: np.ndarray
    decisions: np.ndarray


def _stamp(path: str) -> tuple[int, int]:
    details = Path(path).stat()
    return details.st_size, details.st_mtime_ns


def scan_shard(shard: Shard) -> ShardScan:
    if not Path(shard.path).exists():
        raise ContractError(f"view part is missing: {shard.path}")
    stamp = _stamp(shard.path)
    state = _ViewValidationState()
    games: dict[str, int] = {}
    deals: dict[str, int] = {}
    columns: list[tuple[int, int, int, int]] = []
    decisions = bytearray()
    lines = ShardLines(shard)
    for view in read_views(lines):
        state.add(view, shard.origin)
        columns.append(
            (
                games.setdefault(view.game_id, len(games)),
                deals.setdefault(view.deal_group_id, len(deals)),
                SPLIT_CODES[view.split],
                _ownership_eligible(view) * OBJECTIVES["ownership"]
                + _imitation_eligible(view) * OBJECTIVES["imitation"],
            )
        )
        decisions += hashlib.blake2b(view.decision_id.encode("utf-8"), digest_size=16).digest()
    table = np.array(columns, dtype=np.int32).reshape(-1, 4)
    return ShardScan(
        sha256=lines.sha256,
        stamp=stamp,
        games=list(games),
        game_splits=[state.games[game][0] for game in games],
        game_deals=[state.game_deals[game] for game in games],
        deals=state.deals,
        deal_names=list(deals),
        game_codes=table[:, 0],
        deal_codes=table[:, 1],
        splits=table[:, 2].astype(np.uint8),
        objectives=table[:, 3].astype(np.uint8),
        decisions=np.frombuffer(bytes(decisions), dtype=np.uint64).reshape(-1, 2),
    )


class ShardWorker(Dataset):
    """Runs tasks. Keeps shards open, because the next task usually continues one."""

    OPEN_SHARDS = 8

    def __init__(self) -> None:
        self._open: dict[str, ShardLines] = {}

    def __getitem__(self, task: ScanTask | ReadTask) -> ShardScan | list[EncodedView]:
        if isinstance(task, ScanTask):
            return scan_shard(task.shard)
        return self._read(task)

    def _lines(self, task: ReadTask) -> ShardLines:
        path = task.shard.path
        lines = self._open.pop(path, None)
        if lines is not None and lines.rows > task.rows[0]:
            lines.close()
            lines = None
        if lines is None:
            if not Path(path).exists() or _stamp(path) != task.stamp:
                raise ContractError(f"{task.shard.identity}: training views changed after the scan")
            lines = ShardLines(task.shard)
        while len(self._open) >= self.OPEN_SHARDS:
            self._open.pop(next(iter(self._open))).close()
        return lines

    def _read(self, task: ReadTask) -> list[EncodedView]:
        lines = self._lines(task)
        shard = task.shard
        views: list[EncodedView] = []
        if len(task.rows):
            wanted = iter(task.rows.tolist())
            row = next(wanted)
            for line in lines:
                if lines.rows - 1 < row:
                    continue
                views.append(self._encode(parse_line(line, shard), task))
                row = next(wanted, -1)
                if row < 0:
                    break
            else:
                raise ContractError(f"{shard.identity}: row count differs")
        if task.finish:
            lines.finish()
            lines.close()
        else:
            self._open[shard.path] = lines
        return views

    @staticmethod
    def _encode(payload: dict[str, Any], task: ReadTask) -> EncodedView:
        # The scan validated these bytes. This is the last check before optimization.
        if payload["split"] != task.split:
            raise ContractError(
                f"{task.objective} {task.split} data contains a record "
                f"from the {payload['split']} split"
            )
        if not payload["metadata"]["eligibility"][task.objective]:
            raise ContractError(f"{task.objective} {task.split} data contains an ineligible record")
        return encode_payload(payload, demonstration=task.objective == "imitation")


class _Tasks(Sampler):
    def __init__(self) -> None:
        self.tasks: Iterable[ScanTask | ReadTask] = ()

    def __iter__(self) -> Iterator[Any]:
        return iter(self.tasks)


def _unchanged(result: Any) -> Any:
    return result


class ShardReader:
    """One pool of workers for the whole run. With no workers it reads in this process."""

    def __init__(self, workers: int = 0, prefetch: int = 4) -> None:
        self.workers = workers
        self.prefetch = prefetch
        self._local = ShardWorker()
        self._tasks = _Tasks()
        self._loader: DataLoader | None = None

    def run(self, tasks: Iterable[ScanTask | ReadTask]) -> Iterator[Any]:
        if self.workers == 0:
            return (self._local[task] for task in tasks)
        if self._loader is None:
            self._loader = DataLoader(
                self._local,
                batch_size=None,
                sampler=self._tasks,
                num_workers=self.workers,
                collate_fn=_unchanged,
                prefetch_factor=self.prefetch,
                persistent_workers=True,
                # Its own generator, so that reading never moves the training generators.
                generator=torch.Generator().manual_seed(0),
            )
        self._tasks.tasks = tasks
        return iter(self._loader)

    def close(self) -> None:
        self._loader = None

    def __enter__(self) -> ShardReader:
        return self

    def __exit__(self, *_details: object) -> None:
        self.close()
