"""Streaming, shuffling and record limits."""

from __future__ import annotations

import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
from literature_ai.contracts.errors import ContractError
from literature_ai.data.collate import collate_supervised
from literature_ai.data.dataset import load_supervised_jsonl
from literature_ai.data.ordering import EpochOrder, shuffled_order
from literature_ai.data.reader import ShardReader
from literature_ai.data.records import StreamedRecords, ViewIndex
from literature_ai.training.config import TrainingConfig
from literature_ai.training.data_plan import DataPlan
from tests.training.view_helpers import random_view
from tests.training.view_io import write_view_dir

GAMES, PER_GAME, BLOCKS = 12, 25, 4


def make_rows(
    prefix: str, games: int, split: str = "train", per_game: int = PER_GAME, seed: int = 0
) -> list[dict]:
    generator = random.Random(f"{prefix}{seed}")
    rows = []
    for game in range(games):
        for decision in range(per_game):
            row = random_view(generator, f"{prefix}{game}", split)
            row["decisionId"] = f"{prefix}{game}-d{decision}"
            row["input"]["difficulty"] = generator.choice([0, 50, 100])
            rows.append(row)
    return rows


def write_blocks(root: Path, blocks: list[list[dict]]) -> Path:
    for number, rows in enumerate(blocks):
        write_view_dir(root / f"block-{number}", rows)
    manifest = {
        "schemaVersion": "literature-training-view/3",
        "views": sum(map(len, blocks)),
        "blocks": [
            {"name": f"block-{number}", "views": len(rows)} for number, rows in enumerate(blocks)
        ],
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


@pytest.fixture(scope="module")
def dataset(tmp_path_factory) -> Path:
    rows = make_rows("t", GAMES)
    size = len(rows) // BLOCKS
    blocks = [rows[start : start + size] for start in range(0, len(rows), size)]
    blocks[1] += make_rows("v", 2, "validation")
    blocks[2] += make_rows("x", 2, "test")
    return write_blocks(tmp_path_factory.mktemp("views"), blocks)


def key(record) -> tuple:
    return record.game_id, record.observation.tobytes(), record.owners.tobytes()


def stream(path: Path, workers: int = 0, limit: int | None = None, keep: int = 0, **order):
    with ShardReader(workers) as reader:
        records = StreamedRecords(ViewIndex(path, reader), reader, "train", "ownership", keep)
        records = records.limited(limit, seed=3)
        epochs = order.pop("epochs", 1)
        skip = order.pop("skip", 0)
        return [
            [
                [key(record) for record in batch]
                for batch in records.batches(16, EpochOrder(5, epoch, **order), skip)
            ]
            for epoch in range(epochs)
        ]


def flat(batches: list[list[tuple]]) -> list[tuple]:
    return [record for batch in batches for record in batch]


@pytest.mark.parametrize("buffer", [0, 1, 40, 10_000])
@pytest.mark.parametrize("keep", [0, 10_000])
def test_every_eligible_record_comes_once_per_epoch(dataset, buffer, keep) -> None:
    expected = [
        (view.game_id, None, view.owners.astype(np.int8).tobytes())
        for view in load_supervised_jsonl(dataset, "train").examples
    ]
    for epoch in stream(dataset, buffer=buffer, keep=keep, epochs=2):
        found = [(game, None, owners) for game, _observation, owners in flat(epoch)]
        assert Counter(found) == Counter(expected)
        assert (found == expected) == (buffer <= 1)
        assert {len(batch) for batch in epoch[:-1]} == {16}


def test_the_number_of_workers_never_changes_the_batches(dataset) -> None:
    alone = stream(dataset, buffer=40, epochs=2)
    assert stream(dataset, workers=2, buffer=40, epochs=2) == alone
    assert stream(dataset, workers=3, buffer=40, epochs=2, limit=90) == stream(
        dataset, buffer=40, epochs=2, limit=90
    )


def test_order_depends_on_seed_and_epoch_and_separates_games(dataset) -> None:
    first, second = stream(dataset, buffer=60, epochs=2)
    assert first != second
    assert stream(dataset, buffer=60, epochs=2) == [first, second]
    stored = stream(dataset, buffer=0)[0]

    def games_per_batch(batches) -> float:
        return float(np.mean([len({game for game, *_rest in batch}) for batch in batches]))

    assert games_per_batch(stored) < 2
    assert games_per_batch(first) > 4


@pytest.mark.parametrize("skip", [1, 7, 17])
@pytest.mark.parametrize("keep", [0, 10_000])
def test_skipping_continues_the_same_epoch(dataset, skip, keep) -> None:
    whole = stream(dataset, buffer=40, keep=keep)[0]
    assert stream(dataset, buffer=40, keep=keep, skip=skip)[0] == whole[skip:]


@pytest.mark.parametrize(("count", "buffer"), [(0, 8), (5, 8), (1000, 64), (1000, 2)])
def test_a_record_is_never_needed_before_the_buffer_reaches_it(count, buffer) -> None:
    positions = shuffled_order(count, EpochOrder(1, 0, buffer))
    assert sorted(positions.tolist()) == list(range(count))
    assert all(position < step + buffer for step, position in enumerate(positions.tolist()))


def test_only_the_buffer_is_held_in_memory(dataset, monkeypatch) -> None:
    """Counts decoded records that were not handed out yet."""
    decoded = []
    encode = ShardReader(0)._local._encode

    def count(payload, task):
        decoded.append(1)
        return encode(payload, task)

    monkeypatch.setattr("literature_ai.data.reader.ShardWorker._encode", staticmethod(count))
    monkeypatch.setattr("literature_ai.data.records.CHUNK_ROWS", 8)
    with ShardReader() as reader:
        records = StreamedRecords(ViewIndex(dataset, reader), reader, "train", "ownership")
        ahead = []
        handed_out = 0
        for batch in records.batches(4, EpochOrder(1, 0, 32)):
            handed_out += len(batch)
            ahead.append(len(decoded) - handed_out)
    assert handed_out == len(records)
    assert max(ahead) <= 32 + 8


# Limits


def plan(path: Path, **changes) -> DataPlan:
    return DataPlan.for_supervised(TrainingConfig(dataset_path=str(path), **changes))


def test_limits_select_after_split_and_eligibility(dataset, capsys) -> None:
    def games(**changes):
        with plan(dataset, **changes).open() as data:
            assert data.validation is not None
            selected = [
                [key(record) for [record] in source.batches(1)]
                for source in (data.train, data.validation)
            ]
            return selected, data.metadata

    (train, validation), metadata = games()
    assert metadata["trainRecords"] == metadata["trainRecordsEligible"] == len(train)
    (few, some), metadata = games(max_train_records=64, max_validation_records=10)
    assert (len(few), len(some)) == (64, 10)
    assert (metadata["trainRecords"], metadata["validationRecords"]) == (64, 10)
    assert metadata["trainRecordsEligible"] == len(train)
    assert "train: 64 records selected of" in capsys.readouterr().err
    assert set(few) <= set(train) and set(some) <= set(validation)
    assert {game[0] for game, *_rest in few} == {"t"}
    assert {game[0] for game, *_rest in some} == {"v"}
    # A sample of the whole split, not its first games.
    assert len({game for game, *_rest in few}) == GAMES
    assert games(max_train_records=64, max_validation_records=10)[0] == [few, some]
    assert games(max_train_records=64, seed=8)[0][0] != few
    # The two limits do not influence each other.
    assert games(max_train_records=64)[0] == [few, validation]
    assert games(max_train_records=10**9)[0][0] == train


@pytest.mark.parametrize("objective", ["ownership", "imitation"])
def test_mid_epoch_validation_does_not_reset_training_reader(dataset, objective) -> None:
    def selected(workers: int) -> DataPlan:
        config = TrainingConfig(
            dataset_path=str(dataset),
            demonstration_path=str(dataset),
            validation_demonstration_path=str(dataset),
            stage="imitation" if objective == "imitation" else "supervised",
            data_workers=workers,
            prefetch_chunks=1,
            shuffle_buffer=16,
        )
        if objective == "imitation":
            return DataPlan.for_imitation(config)
        return DataPlan.for_supervised(config)

    order = EpochOrder(5, 0, 16)
    with selected(0).open() as serial:
        assert serial.validation is not None
        expected_train = [
            key(record) for batch in serial.train.batches(16, order) for record in batch
        ]
        expected_validation = [
            key(record) for batch in serial.validation.batches(16) for record in batch
        ]

    with selected(2).open() as data:
        assert data.validation is not None
        # Neither split fits in the retained-record cache: exercise the live loaders.
        assert len(data.train) > data.train.keep
        assert len(data.validation) > data.validation.keep
        assert data.train.index is data.validation.index
        training = data.train.batches(16, order)
        actual = [key(record) for record in next(training)]
        for _ in range(2):
            measured = [
                key(record) for batch in data.validation.batches(16) for record in batch
            ]
            assert measured == expected_validation
            actual.extend(key(record) for record in next(training))
        actual.extend(key(record) for batch in training for record in batch)
        assert actual == expected_train


def test_limits_do_not_hide_shared_games(tmp_path) -> None:
    train = make_rows("same", 2)
    shared = [json.loads(json.dumps(row)) for row in train[:PER_GAME]]
    for row in shared:
        row["split"] = "validation"
    left = write_view_dir(tmp_path / "left", train)
    right = write_view_dir(tmp_path / "right", shared + make_rows("own", 1, "validation"))
    limited = plan(
        left, validation_dataset_path=str(right), max_train_records=1, max_validation_records=1
    )
    with pytest.raises(ContractError, match="leakage"), limited.open():
        pass


# Integrity


def problem(path: Path, workers: int, message: str) -> None:
    with ShardReader(workers) as reader, pytest.raises(ContractError, match=message):
        ViewIndex(path, reader)


@pytest.mark.parametrize("workers", [0, 2])
def test_problems_across_shards_are_found(tmp_path, workers) -> None:
    rows = make_rows("a", 1, per_game=4)
    other = make_rows("b", 1, per_game=4)
    other[2]["decisionId"] = rows[1]["decisionId"]
    problem(write_blocks(tmp_path / "twice", [rows, other]), workers, "duplicate decision")
    other = make_rows("b", 1, "validation", per_game=4)
    for row in other:
        row["dealGroupId"] = rows[0]["dealGroupId"]
    problem(write_blocks(tmp_path / "deal", [rows, other]), workers, "deal group a0 crosses")
    broken = write_blocks(tmp_path / "bytes", [rows, make_rows("b", 1, per_game=4)])
    part = broken / "block-1" / "part-00000.jsonl"
    part.write_bytes(part.read_bytes().replace(b'"b0-d1"', b'"b0-d9"'))
    problem(broken, workers, "checksum differs")


@pytest.mark.parametrize("workers", [0, 2])
def test_changes_after_the_scan_are_found(tmp_path, workers) -> None:
    path = write_view_dir(tmp_path / "views", make_rows("a", 3))
    part = path / "part-00000.jsonl"
    with ShardReader(workers) as reader:
        records = StreamedRecords(ViewIndex(path, reader), reader, "train", "ownership")
        assert sum(map(len, records.batches(16))) == len(records)
        before, original = part.stat(), part.read_bytes()
        changed = original.replace(b'"a2-d9"', b'"a2-dx"')
        assert changed != original
        part.write_bytes(changed)
        with pytest.raises(ContractError, match="changed after the scan"):
            list(records.batches(16))
        # Even with the size and time of the original.
        os.utime(part, ns=(before.st_atime_ns, before.st_mtime_ns))
        with pytest.raises(ContractError, match="checksum differs"):
            list(records.batches(16))


def test_a_record_of_another_split_is_refused_when_decoded(dataset) -> None:
    with ShardReader() as reader:
        index = ViewIndex(dataset, reader)
        records = StreamedRecords(index, reader, "train", "ownership")
        for split in ("validation", "test"):
            records.positions = index.eligible(split, "ownership")
            with pytest.raises(ContractError, match=f"from the {split} split"):
                next(records.batches(4))


def test_streamed_batches_equal_batches_of_parsed_views(dataset) -> None:
    cpu = torch.device("cpu")
    parsed = load_supervised_jsonl(dataset, "train")
    with ShardReader() as reader:
        records = StreamedRecords(ViewIndex(dataset, reader), reader, "train", "ownership")
        for encoded, views in zip(records.batches(16), parsed.batches(16), strict=True):
            left, right = collate_supervised(encoded, cpu), collate_supervised(views, cpu)
            assert left.keys() == right.keys()
            events = left.pop("event_batch"), right.pop("event_batch")
            for one, two in [(left, right), events]:
                for name, value in one.items():
                    if torch.is_tensor(value):
                        assert torch.equal(value, two[name]), name


def test_files_without_a_manifest_can_be_streamed(tmp_path) -> None:
    path = tmp_path / "views.jsonl"
    text = "".join(json.dumps(row) + "\n" for row in make_rows("a", 2))
    path.write_text(text, encoding="utf-8")
    with ShardReader() as reader:
        index = ViewIndex(path, reader)
    assert index.shards[0].sha256 == hashlib.sha256(text.encode()).hexdigest()
