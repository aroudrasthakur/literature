from __future__ import annotations

import gzip
import hashlib
import json
import sys
import zlib
from pathlib import Path

import pytest
import torch
from literature_ai.contracts.errors import ContractError
from literature_ai.data.dataset import (
    _canonical_json,
    _collect_shard_identities,
    _sha256_text,
    load_supervised_jsonl,
    validate_training_views,
)
from literature_ai.data.streaming import StreamingTrainingViews
from literature_ai.training.checkpoints import load_training_checkpoint
from literature_ai.training.runner import run_supervised
from tests.training.observability_helpers import FakeWandb, supervised_config
from tests.training.view_helpers import make_training_view
from tests.training.view_io import write_view_dir


def _gzip_dir(
    path: Path, rows: list[dict], split: str = "all", name: str = "part-00000.jsonl.gz"
) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row) + "\n" for row in rows)
    part = path / name
    part.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(part, "wt", encoding="utf-8") as handle:
        handle.write(text)
    (path / "manifest.json").write_text(
        json.dumps(
            {
                "schemaVersion": "literature-training-view/3",
                "datasetSchema": "literature-dataset/2",
                "split": split,
                "views": len(rows),
                "files": [
                    {
                        "path": name.replace("\\", "/"),
                        "rows": len(rows),
                        "contentSha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_nested_checksum_and_same_basename(tmp_path) -> None:
    nested = tmp_path / "nested"
    _gzip_dir(
        nested,
        [make_training_view("g-nested", "deal-nested")],
        name="blocks/a/part-00000.jsonl.gz",
    )
    assert validate_training_views(nested)["records"] == 1

    left = _gzip_dir(tmp_path / "left", [make_training_view("g-left", "deal-left")])
    right = _gzip_dir(
        tmp_path / "right",
        [make_training_view("g-right", "deal-right", split="validation")],
    )
    merged = tmp_path / "merged"
    merged.mkdir()
    (merged / "manifest.json").write_text(
        json.dumps(
            {
                "schemaVersion": "literature-training-view/3",
                "datasetSchema": "literature-dataset/2",
                "views": 2,
                "sources": [
                    {"name": "../left", "views": 1},
                    {"name": "../right", "views": 1},
                ],
            }
        ),
        encoding="utf-8",
    )
    assert validate_training_views(merged)["records"] == 2
    _ = left
    _ = right

    shard = nested / "blocks/a/part-00000.jsonl.gz"
    shard.write_bytes(b"not-gzip")
    with pytest.raises(ContractError, match="unreadable|checksum"):
        validate_training_views(nested)


def test_checksum_and_row_contract(tmp_path) -> None:
    directory = write_view_dir(tmp_path / "views", [make_training_view()])
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))

    missing = dict(manifest)
    missing["files"] = [{"path": "part-00000.jsonl", "rows": 1}]
    (directory / "manifest.json").write_text(json.dumps(missing), encoding="utf-8")
    with pytest.raises(ContractError, match="checksum"):
        validate_training_views(directory)

    bad_format = dict(manifest)
    bad_format["files"] = [{"path": "part-00000.jsonl", "rows": 1, "contentSha256": "ZZ"}]
    (directory / "manifest.json").write_text(json.dumps(bad_format), encoding="utf-8")
    with pytest.raises(ContractError, match="checksum"):
        validate_training_views(directory)

    wrong = dict(manifest)
    wrong["files"] = [
        {
            "path": "part-00000.jsonl",
            "rows": 1,
            "contentSha256": "0" * 64,
        }
    ]
    (directory / "manifest.json").write_text(json.dumps(wrong), encoding="utf-8")
    with pytest.raises(ContractError, match="checksum"):
        validate_training_views(directory)

    rows = dict(manifest)
    rows["files"] = [
        {
            "path": "part-00000.jsonl",
            "rows": 9,
            "contentSha256": manifest["files"][0]["contentSha256"],
        }
    ]
    rows["views"] = 9
    (directory / "manifest.json").write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(ContractError, match="row count"):
        validate_training_views(directory)

    duplicate = dict(manifest)
    duplicate["files"] = [manifest["files"][0], manifest["files"][0]]
    duplicate["views"] = 2
    (directory / "manifest.json").write_text(json.dumps(duplicate), encoding="utf-8")
    with pytest.raises(ContractError, match="duplicate"):
        validate_training_views(directory)


def test_invalid_jsonl_and_truncated_gzip(tmp_path) -> None:
    directory = tmp_path / "bad-json"
    directory.mkdir()
    text = "{not-json\n"
    (directory / "part-00000.jsonl").write_text(text, encoding="utf-8")
    (directory / "manifest.json").write_text(
        json.dumps(
            {
                "schemaVersion": "literature-training-view/3",
                "datasetSchema": "literature-dataset/2",
                "views": 1,
                "files": [
                    {
                        "path": "part-00000.jsonl",
                        "rows": 1,
                        "contentSha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ContractError, match="JSONL"):
        validate_training_views(directory)

    truncated = _gzip_dir(tmp_path / "trunc", [make_training_view("g-trunc", "deal-trunc")])
    (truncated / "part-00000.jsonl.gz").write_bytes(b"\x1f\x8btruncated")
    with pytest.raises(ContractError, match="unreadable"):
        validate_training_views(truncated)


def test_empty_split_blocks_are_legitimate(tmp_path) -> None:
    empty = tmp_path / "empty-val"
    empty.mkdir()
    (empty / "manifest.json").write_text(
        json.dumps(
            {
                "schemaVersion": "literature-training-view/3",
                "datasetSchema": "literature-dataset/2",
                "split": "validation",
                "views": 0,
                "files": [],
            }
        ),
        encoding="utf-8",
    )
    assert validate_training_views(empty)["records"] == 0
    with pytest.raises(ContractError, match="empty"):
        load_supervised_jsonl(empty)

    nonempty = write_view_dir(
        tmp_path / "train-block",
        [make_training_view("g-train", "deal-train")],
        split="train",
    )
    nested = tmp_path / "nested-empty"
    nested.mkdir()
    (nested / "block-00000").mkdir()
    for item in nonempty.iterdir():
        (nested / "block-00000" / item.name).write_bytes(item.read_bytes())
    (nested / "block-00001").mkdir()
    (nested / "block-00001" / "manifest.json").write_text(
        (empty / "manifest.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (nested / "manifest.json").write_text(
        json.dumps(
            {
                "schemaVersion": "literature-training-view/3",
                "datasetSchema": "literature-dataset/2",
                "split": "all",
                "views": 1,
                "blocks": [
                    {"name": "block-00000", "views": 1},
                    {"name": "block-00001", "views": 0},
                ],
            }
        ),
        encoding="utf-8",
    )
    assert validate_training_views(nested)["records"] == 1

    declared_empty = json.loads(
        (nested / "block-00001" / "manifest.json").read_text(encoding="utf-8")
    )
    declared_empty["views"] = 0
    (nested / "block-00000" / "manifest.json").write_text(
        json.dumps({**declared_empty, "views": 0, "files": []}),
        encoding="utf-8",
    )
    with pytest.raises(ContractError, match="record count|missing"):
        validate_training_views(nested)


def test_portable_paths_spaces_cycles_and_traversal(tmp_path) -> None:
    spaced = tmp_path / "view dir"
    write_view_dir(spaced, [make_training_view("g-space", "deal-space")])
    moved = tmp_path / "moved bundle"
    moved.mkdir()
    target = moved / "views"
    target.mkdir()
    for item in spaced.iterdir():
        (target / item.name).write_bytes(item.read_bytes())
    assert validate_training_views(target)["records"] == 1
    streamed = [view.decision_id for view in StreamingTrainingViews(target)]
    assert streamed == ["g-space-d0"]

    sibling = tmp_path / "sibling-merge"
    sibling.mkdir()
    (sibling / "manifest.json").write_text(
        json.dumps(
            {
                "schemaVersion": "literature-training-view/3",
                "views": 1,
                "sources": [{"name": "../view dir", "views": 1}],
            }
        ),
        encoding="utf-8",
    )
    assert validate_training_views(sibling)["records"] == 1

    absolute = tmp_path / "absolute"
    absolute.mkdir()
    (absolute / "manifest.json").write_text(
        json.dumps(
            {
                "schemaVersion": "literature-training-view/3",
                "views": 1,
                "sources": [{"name": str(spaced), "views": 1}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ContractError, match="absolute|portable"):
        validate_training_views(absolute)

    traversal = tmp_path / "bundle" / "merged"
    traversal.mkdir(parents=True)
    (traversal / "manifest.json").write_text(
        json.dumps(
            {
                "schemaVersion": "literature-training-view/3",
                "views": 1,
                "sources": [{"name": "../../view dir", "views": 1}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ContractError, match="escape|missing"):
        validate_training_views(traversal)

    missing = tmp_path / "missing-source"
    missing.mkdir()
    (missing / "manifest.json").write_text(
        json.dumps(
            {
                "schemaVersion": "literature-training-view/3",
                "views": 1,
                "sources": [{"name": "../absent", "views": 1}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ContractError, match="missing"):
        validate_training_views(missing)


def _flip(path: Path, original: bytes, position: int, bit: int) -> None:
    damaged = bytearray(original)
    damaged[position] ^= 1 << bit
    path.write_bytes(bytes(damaged))


def test_every_damaged_compressed_shard_is_reported_the_same_way(tmp_path) -> None:
    directory = _gzip_dir(tmp_path / "views", [make_training_view("g", "d")])
    shard = directory / "part-00000.jsonl.gz"
    original = shard.read_bytes()
    text = gzip.decompress(original)
    refused = 0
    raw_errors = 0
    for position in range(len(original)):
        _flip(shard, original, position, position % 8)
        try:
            if gzip.decompress(shard.read_bytes()) == text:
                continue  # Only the name or date in the header changed.
        except zlib.error:
            raw_errors += 1
        except (OSError, EOFError):
            pass
        with pytest.raises(ContractError):
            validate_training_views(directory)
        refused += 1
    assert refused > len(original) * 0.9
    # Without these the test would not cover the decompressor's own error.
    assert raw_errors > 0


def test_damaged_text_is_a_contract_error(tmp_path) -> None:
    directory = write_view_dir(tmp_path / "views", [make_training_view()])
    part = directory / "part-00000.jsonl"
    part.write_bytes(part.read_bytes().replace(b"heuristic", b"heur\xffstic", 1))
    with pytest.raises(ContractError, match="unreadable"):
        validate_training_views(directory)
    (directory / "manifest.json").write_bytes(b"\xff\xfe{}")
    with pytest.raises(ContractError, match="manifest is unreadable"):
        validate_training_views(directory)


def test_restricted_provenance_never_reaches_training(tmp_path, monkeypatch) -> None:
    """The deal file beside an export must not affect inputs, logs, checkpoints or W&B."""
    fake = FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    monkeypatch.setenv("WANDB_API_KEY", "f" * 40)
    hidden = {
        "sourceManifestSha256": "a1" * 32,
        "fingerprint": "b2" * 32,
        "relatedDealKey": "c3" * 32,
        "generatorSourceHash": "d4" * 32,
    }
    rows = [
        make_training_view("g-train-0", "deal-train-0"),
        make_training_view("g-train-1", "deal-train-1"),
        make_training_view("g-val", "deal-val", split="validation"),
    ]
    directory = _gzip_dir(tmp_path / "views", rows)
    provenance = directory / "restricted-provenance.json"

    def train(name: str) -> tuple[list[torch.Tensor], int]:
        logs, checkpoints = tmp_path / name / "logs", tmp_path / name / "checkpoints"
        run_supervised(
            supervised_config(
                tmp_path / name,
                "online",
                dataset_path=str(directory),
                log_dir=str(logs),
                checkpoint_dir=str(checkpoints),
            )
        )
        payload = load_training_checkpoint(checkpoints / "supervised.pt")
        weights = [value for part in ("transformer", "actor") for value in payload[part].values()]
        return weights, len(fake.runs)

    without, _ = train("without")
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    provenance_payload = {
        "schemaVersion": "literature-view-provenance/1",
        "datasetSchema": "literature-dataset/2",
        "trainingViewSchema": "literature-training-view/3",
        "eligibilityContract": "literature-imitation-eligibility/1",
        "split": manifest.get("split", "all"),
        "views": manifest["views"],
        "sourceManifestSha256": hidden["sourceManifestSha256"],
        "versions": {
            "engineSourceHash": "e" * 64,
            "rulesetId": "literature",
            "rulesetVersion": "1",
            "generatorVersion": "0.6.0",
            "generatorSourceHash": hidden["generatorSourceHash"],
            "streamVersion": "1",
            "memoryVersion": "symbolic-v1.1",
            "beliefProvider": "symbolic/1.1",
        },
        "deals": [
            {
                "gameId": row["gameId"],
                "dealGroupId": row["dealGroupId"],
                "split": row["split"],
                "fingerprint": hidden["fingerprint"],
                "relatedDealKey": hidden["relatedDealKey"],
            }
            for row in rows
        ],
    }
    binding = {
        "datasetSchema": provenance_payload["datasetSchema"],
        "deals": sorted(provenance_payload["deals"], key=lambda item: str(item.get("gameId"))),
        "eligibilityContract": provenance_payload["eligibilityContract"],
        "exportManifestSha256": _sha256_text(
            (directory / "manifest.json").read_text(encoding="utf-8")
        ),
        "schemaVersion": provenance_payload["schemaVersion"],
        "shards": _collect_shard_identities(directory),
        "sourceManifestSha256": provenance_payload["sourceManifestSha256"],
        "split": provenance_payload["split"],
        "trainingViewSchema": provenance_payload["trainingViewSchema"],
        "versions": provenance_payload["versions"],
        "views": provenance_payload["views"],
    }
    provenance_payload["integritySha256"] = _sha256_text(_canonical_json(binding))
    provenance.write_text(json.dumps(provenance_payload), encoding="utf-8")
    assert StreamingTrainingViews(directory).validate()["records"] == 3

    opened: list[str] = []
    recording = True

    def record(event: str, arguments: tuple) -> None:
        if recording and event == "open":
            opened.append(str(arguments[0]))

    sys.addaudithook(record)
    try:
        beside, runs = train("beside")
    finally:
        recording = False
    # Read once, for the check at the end of the first pass over the records.
    # Training starts after it, and never opens the file.
    places = [place for place, path in enumerate(opened) if "restricted-provenance" in path]
    records = [place for place, path in enumerate(opened) if path.endswith("part-00000.jsonl.gz")]
    assert len(places) == 1
    assert records[0] < places[0] < records[1]
    assert all(torch.equal(a, b) for a, b in zip(without, beside, strict=True))

    assert runs == 2
    sent = json.dumps([[run.options, run.rows, run.summary] for run in fake.runs], default=str)
    names = [*hidden.values(), "restricted-provenance", "relatedDealKey"]
    assert [value for value in names if value in sent] == []
    written = [path for path in (tmp_path / "beside").rglob("*") if path.is_file()]
    assert {".jsonl", ".pt"} <= {path.suffix for path in written}
    for path in written:
        content = path.read_bytes()
        assert [value for value in names if value.encode() in content] == [], path


@pytest.mark.parametrize("field", ["dealFingerprint", "fingerprint", "relatedDealKey"])
def test_records_that_carry_deal_information_are_refused(tmp_path, field) -> None:
    for index, place in enumerate(("record", "input", "metadata", "targets")):
        row = make_training_view()
        (row if place == "record" else row[place])[field] = "b2" * 32
        directory = _gzip_dir(tmp_path / str(index), [row])
        with pytest.raises(ContractError):
            validate_training_views(directory)
