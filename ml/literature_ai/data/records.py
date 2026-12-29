"""Training records streamed from disk.

Batches come in an order that depends only on the seed, the epoch and the shuffle
buffer. At most the buffer and a few chunks are in memory at once.
"""

from __future__ import annotations

import copy
import random
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from literature_ai.contracts.errors import ContractError
from literature_ai.data.dataset import (
    Shard,
    ShardPlan,
    _ViewValidationState,
    plan_shards,
    validate_provenance,
)
from literature_ai.data.encoding import EncodedView
from literature_ai.data.ordering import EpochOrder, batches_of, shuffled_order
from literature_ai.data.reader import (
    OBJECTIVES,
    SPLIT_CODES,
    ReadTask,
    ScanTask,
    ShardReader,
    ShardScan,
)
from literature_ai.data.validation_cache import ValidationCache

CHUNK_ROWS = 64
# Reading from several shards at once mixes blocks as well as games.
INTERLEAVED_SHARDS = 4


class ViewIndex:
    """Where every record of a dataset is, and what it may be used for.

    Building it validates the whole dataset: schemas, eligibility, checksums and
    counts per record and shard, then duplicates, split isolation and provenance
    across them.
    It keeps about 20 bytes per record, plus the names of the games.
    """

    def __init__(
        self, path: str | Path, reader: ShardReader, cache_dir: str | Path | None = None
    ) -> None:
        plan = plan_shards(path)
        plan.check_counts([])
        self.cached = False
        self.fingerprint: str | None = None
        if cache_dir is None:
            self._scan(path, plan, reader)
            return
        cache = ValidationCache(path, plan.shards, cache_dir)
        self.fingerprint = cache.fingerprint
        self.cached = cache.load(self)
        if not self.cached:
            self._scan(path, plan, reader)
            cache.store(self)

    def _scan(self, path: str | Path, plan: ShardPlan, reader: ShardReader) -> None:
        state = _ViewValidationState()
        written: list[int] = []
        scans: list[ShardScan] = []
        games: dict[str, int] = {}
        deals: dict[str, int] = {}
        results = reader.run([ScanTask(shard) for shard in plan.shards])
        for shard, scan in zip(plan.shards, results, strict=True):
            for game, split, deal in zip(
                scan.games, scan.game_splits, scan.game_deals, strict=True
            ):
                state.add_game(game, split, deal, shard.origin)
            for deal, split in scan.deals.items():
                state.add_deal(deal, split)
            game_codes = [games.setdefault(game, len(games)) for game in scan.games]
            deal_codes = [deals.setdefault(deal, len(deals)) for deal in scan.deal_names]
            scan.game_codes = np.array(game_codes, dtype=np.int32)[scan.game_codes]
            scan.deal_codes = np.array(deal_codes, dtype=np.int32)[scan.deal_codes]
            written.append(len(scan.splits))
            plan.check_counts(written)
            scans.append(scan)
        self.path = str(path)
        # Files without a manifest get the checksum that the scan measured.
        self.shards: list[Shard] = [
            replace(shard, rows=rows, sha256=scan.sha256)
            for shard, scan, rows in zip(plan.shards, scans, written, strict=True)
        ]
        self.stamps = [scan.stamp for scan in scans]
        self.game_names = list(games)
        self.deal_names = list(deals)
        self.records = sum(written)
        self.shard_of = np.repeat(np.arange(len(written), dtype=np.int32), written)
        self.row_of = _join([np.arange(rows, dtype=np.int32) for rows in written], np.int32)
        self.game_of = _join([scan.game_codes for scan in scans], np.int32)
        self.deal_of = _join([scan.deal_codes for scan in scans], np.int32)
        self.splits = _join([scan.splits for scan in scans], np.uint8)
        self.objectives = _join([scan.objectives for scan in scans], np.uint8)
        self._reject_duplicate_decisions([scan.decisions for scan in scans])
        state.records = self.records
        validate_provenance(path, state)

    def _reject_duplicate_decisions(self, digests: list[np.ndarray]) -> None:
        if not self.records:
            return
        table = np.concatenate(digests)
        order = np.lexsort((table[:, 1], table[:, 0]))
        ranked = table[order]
        repeated = np.flatnonzero((ranked[1:] == ranked[:-1]).all(axis=1))
        if len(repeated):
            first, second = sorted(order[repeated[0] : repeated[0] + 2].tolist())
            places = [
                f"{self.shards[self.shard_of[place]].identity} record {self.row_of[place] + 1}"
                for place in (first, second)
            ]
            raise ContractError(f"duplicate decision in {places[0]} and {places[1]}")

    def count(self, split: str) -> int:
        return int((self.splits == SPLIT_CODES[split]).sum())

    def eligible(self, split: str, objective: str) -> np.ndarray:
        wanted = (self.splits == SPLIT_CODES[split]) & (self.objectives & OBJECTIVES[objective] > 0)
        return np.flatnonzero(wanted)


def _join(parts: list[np.ndarray], kind: Any) -> np.ndarray:
    return np.concatenate(parts) if parts else np.zeros(0, dtype=kind)


class StreamedRecords:
    """The eligible records of one split, read from disk again for every epoch.

    A selection of at most `keep` records stays in memory after it was first read.
    """

    def __init__(
        self, index: ViewIndex, reader: ShardReader, split: str, objective: str, keep: int = 0
    ) -> None:
        self.index = index
        self.reader = reader
        self.split = split
        self.objective = objective
        self.keep = keep
        self.positions = index.eligible(split, objective)
        if not len(self.positions):
            kind = {"ownership": "supervised", "imitation": "demonstration"}[objective]
            raise ContractError(f"{kind} dataset is empty for split {split}")
        self.records_seen = index.count(split)
        self.records_eligible = len(self.positions)
        self._kept: list[EncodedView] | None = None

    def limited(self, limit: int | None, seed: int, mode: str = "random") -> StreamedRecords:
        """A sample of at most `limit` records, always the same for a seed.

        With `mode="games"` whole games are taken, which reads fewer shards.
        """
        if limit is None or limit >= len(self.positions):
            return self
        sample = copy.copy(self)
        generator = random.Random(f"limit:{self.split}:{seed}")
        if mode == "games":
            codes = self.index.game_of[self.positions]
            games, counts = np.unique(codes, return_counts=True)
            order = list(range(len(games)))
            generator.shuffle(order)
            taken: list[int] = []
            total = 0
            for place in order:
                if total + int(counts[place]) <= limit:
                    taken.append(int(games[place]))
                    total += int(counts[place])
                    if total == limit:
                        break
            mask = np.isin(codes, taken)
            sample.positions = self.positions[mask] if taken else self.positions[:limit]
            return sample
        chosen = generator.sample(range(len(self.positions)), limit)
        sample.positions = self.positions[np.sort(np.array(chosen))]
        return sample

    def __len__(self) -> int:
        return len(self.positions)

    def require(self, split: str, objective: str) -> None:
        if (self.split, self.objective) != (split, objective):
            raise ContractError(
                f"{objective} {split} data was replaced by {self.objective} {self.split} data"
            )

    def game_ids(self) -> set[str]:
        return self._names(self.index.game_of, self.index.game_names)

    def deal_group_ids(self) -> set[str]:
        return self._names(self.index.deal_of, self.index.deal_names)

    def _names(self, codes: np.ndarray, names: list[str]) -> set[str]:
        return {names[code] for code in np.unique(codes[self.positions])}

    def batches(
        self, batch_size: int, order: EpochOrder | None = None, skip: int = 0
    ) -> Iterator[list[EncodedView]]:
        """One epoch, without the first `skip` batches. Those are not decoded again."""
        if len(self.positions) <= self.keep:
            if self._kept is None:
                self._kept = [view for batch in self._stream(CHUNK_ROWS, None, 0) for view in batch]
            yield from batches_of(self._kept, batch_size, order, skip)
            return
        yield from self._stream(batch_size, order, skip)

    def _stream(
        self, batch_size: int, order: EpochOrder | None, skip: int
    ) -> Iterator[list[EncodedView]]:
        emitted = shuffled_order(len(self.positions), order)[skip * batch_size :]
        needed = np.zeros(len(self.positions), dtype=bool)
        needed[emitted] = True
        tasks: list[tuple[int, np.ndarray]] = []
        places: list[np.ndarray] = []
        start = 0
        for shard, positions in self._chunks(order):
            used = np.flatnonzero(needed[start : start + len(positions)])
            if len(used):
                tasks.append((shard, self.index.row_of[positions[used]]))
                places.append((start + used).astype(np.int32))
            start += len(positions)
        last = {shard: number for number, (shard, _rows) in enumerate(tasks)}
        results = self.reader.run(
            ReadTask(
                self.index.shards[shard],
                self.index.stamps[shard],
                rows,
                self.split,
                self.objective,
                finish=last[shard] == number,
            )
            for number, (shard, rows) in enumerate(tasks)
        )
        arrivals = zip(places, results, strict=False)
        waiting: dict[int, EncodedView] = {}
        batch: list[EncodedView] = []
        for place in map(int, emitted):
            while place not in waiting:
                numbers, views = next(arrivals)
                waiting.update(zip(numbers.tolist(), views, strict=True))
            batch.append(waiting.pop(place))
            if len(batch) == batch_size:
                yield batch
                batch = []
        # Reads what is left, so that the checksum of every shard has been checked.
        for _rest in arrivals:
            pass
        if batch:
            yield batch

    def _chunks(self, order: EpochOrder | None) -> list[tuple[int, np.ndarray]]:
        """Runs of records of one shard. Shuffling takes them from several shards in turn."""
        shards = self.index.shard_of[self.positions]
        starts = np.flatnonzero(np.diff(shards, prepend=-1))
        groups = np.split(self.positions, starts[1:])
        queues = [
            (
                int(self.index.shard_of[group[0]]),
                np.split(group, range(CHUNK_ROWS, len(group), CHUNK_ROWS)),
            )
            for group in groups
        ]
        if order is None or order.buffer <= 1:
            return [(shard, chunk) for shard, chunks in queues for chunk in chunks]
        order.generator("shards").shuffle(queues)
        waiting = [(shard, iter(chunks)) for shard, chunks in reversed(queues)]
        active = [waiting.pop() for _ in range(min(INTERLEAVED_SHARDS, len(waiting)))]
        mixed = []
        while active:
            for lane in list(active):
                chunk = next(lane[1], None)
                if chunk is not None:
                    mixed.append((lane[0], chunk))
                elif waiting:
                    active[active.index(lane)] = waiting.pop()
                else:
                    active.remove(lane)
        return mixed
