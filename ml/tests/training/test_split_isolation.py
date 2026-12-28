from __future__ import annotations

import hashlib
import json

import pytest
from literature_ai.contracts.errors import ContractError
from literature_ai.data.dataset import (
    iter_training_views,
    load_supervised_jsonl,
    validate_view_isolation,
)
from tests.training.view_helpers import make_training_view


def test_python_rejects_cross_split_and_duplicate_records(tmp_path) -> None:
    train = make_training_view("g-train", "deal-shared", split="train")
    leaked = make_training_view("g-test", "deal-shared", split="test")
    path = tmp_path / "leak.jsonl"
    path.write_text(json.dumps(train) + "\n" + json.dumps(leaked) + "\n", encoding="utf-8")
    with pytest.raises(ContractError, match="deal group"):
        load_supervised_jsonl(path)

    duplicate = make_training_view("g-dup", "deal-dup")
    dup_path = tmp_path / "dup.jsonl"
    dup_path.write_text(
        json.dumps(duplicate) + "\n" + json.dumps(duplicate) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ContractError, match="duplicate decision"):
        validate_view_isolation(dup_path)

    missing = make_training_view("g-missing")
    missing["dealGroupId"] = ""
    with pytest.raises(ContractError, match="dealGroupId"):
        load_supervised_jsonl(_write(tmp_path / "missing.jsonl", missing))

    crossed = make_training_view("same-game", "deal-x", split="train")
    other = make_training_view("same-game", "deal-x", split="validation")
    other["decisionId"] = "same-game-d1"
    cross_path = tmp_path / "cross.jsonl"
    cross_path.write_text(json.dumps(crossed) + "\n" + json.dumps(other) + "\n", encoding="utf-8")
    with pytest.raises(ContractError, match="crosses splits"):
        validate_view_isolation(cross_path)

    left = make_training_view("g-left", "deal-shard", split="train")
    right = make_training_view("g-right", "deal-shard", split="test")
    left_text = json.dumps(left) + "\n"
    right_text = json.dumps(right) + "\n"
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    (shard_dir / "part-00000.jsonl").write_text(left_text, encoding="utf-8")
    (shard_dir / "part-00001.jsonl").write_text(right_text, encoding="utf-8")
    (shard_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schemaVersion": "literature-training-view/3",
                "datasetSchema": "literature-dataset/2",
                "files": [
                    {
                        "path": "part-00000.jsonl",
                        "rows": 1,
                        "contentSha256": hashlib.sha256(left_text.encode("utf-8")).hexdigest(),
                    },
                    {
                        "path": "part-00001.jsonl",
                        "rows": 1,
                        "contentSha256": hashlib.sha256(right_text.encode("utf-8")).hexdigest(),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ContractError, match="deal group"):
        validate_view_isolation(shard_dir)


def test_python_rejects_missing_shard_and_wrong_row_count(tmp_path) -> None:
    row = make_training_view()
    missing = tmp_path / "missing-shard"
    missing.mkdir()
    (missing / "manifest.json").write_text(
        json.dumps(
            {
                "schemaVersion": "literature-training-view/3",
                "files": [
                    {
                        "path": "part-00000.jsonl",
                        "rows": 1,
                        "contentSha256": "0" * 64,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ContractError, match="missing"):
        list(iter_training_views(missing))

    counted = tmp_path / "row-count"
    counted.mkdir()
    text = json.dumps(row) + "\n"
    (counted / "part-00000.jsonl").write_text(text, encoding="utf-8")
    (counted / "manifest.json").write_text(
        json.dumps(
            {
                "schemaVersion": "literature-training-view/3",
                "files": [
                    {
                        "path": "part-00000.jsonl",
                        "rows": 2,
                        "contentSha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ContractError, match="row count"):
        list(iter_training_views(counted))


def _write(path, payload):
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    return path
