from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import pytest
from literature_ai.contracts.errors import ContractError
from literature_ai.data.dataset import (
    load_supervised_jsonl,
    validate_training_views,
)
from literature_ai.data.streaming import StreamingTrainingViews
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
