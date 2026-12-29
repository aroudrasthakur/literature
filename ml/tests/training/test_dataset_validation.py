from __future__ import annotations

import json

import pytest
from literature_ai.contracts.errors import ContractError
from literature_ai.data.dataset import validate_training_views
from literature_ai.data.streaming import StreamingTrainingViews
from tests.training.view_helpers import make_training_view
from tests.training.view_io import write_view_dir


def test_two_valid_independent_corpora(tmp_path) -> None:
    left = write_view_dir(
        tmp_path / "left",
        [make_training_view("g-left", "deal-left")],
    )
    right = write_view_dir(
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
                    {"name": str(left), "views": 1},
                    {"name": str(right), "views": 1},
                ],
            }
        ),
        encoding="utf-8",
    )
    report = validate_training_views(merged)
    assert report["records"] == 2
    assert report["games"] == 2


def test_duplicate_decisions_and_games_across_blocks(tmp_path) -> None:
    first = write_view_dir(tmp_path / "a", [make_training_view("shared", "deal-a")])
    duplicate_decision = make_training_view("other", "deal-b")
    duplicate_decision["decisionId"] = "shared-d0"
    second = write_view_dir(tmp_path / "b", [duplicate_decision])
    nested = tmp_path / "dup-decision"
    nested.mkdir()
    (nested / "manifest.json").write_text(
        json.dumps(
            {
                "schemaVersion": "literature-training-view/3",
                "views": 2,
                "blocks": [
                    {"name": "a", "views": 1},
                    {"name": "b", "views": 1},
                ],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "a").rename(nested / "a")
    (tmp_path / "b").rename(nested / "b")
    with pytest.raises(ContractError, match="duplicate decision"):
        validate_training_views(nested)

    game_left = write_view_dir(tmp_path / "g1", [make_training_view("same-game", "deal-1")])
    other = make_training_view("same-game", "deal-1")
    other["decisionId"] = "same-game-d1"
    game_right = write_view_dir(tmp_path / "g2", [other])
    games = tmp_path / "dup-game"
    games.mkdir()
    (games / "manifest.json").write_text(
        json.dumps(
            {
                "schemaVersion": "literature-training-view/3",
                "views": 2,
                "sources": [
                    {"name": str(game_left), "views": 1},
                    {"name": str(game_right), "views": 1},
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ContractError, match="duplicate game"):
        validate_training_views(games)
    _ = first
    _ = second


def test_deal_group_cannot_cross_validation_or_test(tmp_path) -> None:
    train = write_view_dir(
        tmp_path / "train",
        [make_training_view("g-train", "deal-shared", split="train")],
    )
    validation = write_view_dir(
        tmp_path / "validation",
        [make_training_view("g-val", "deal-shared", split="validation")],
    )
    test = write_view_dir(
        tmp_path / "test",
        [make_training_view("g-test", "deal-shared", split="test")],
    )
    for other in (validation, test):
        merged = tmp_path / f"cross-{other.name}"
        merged.mkdir()
        (merged / "manifest.json").write_text(
            json.dumps(
                {
                    "schemaVersion": "literature-training-view/3",
                    "views": 2,
                    "sources": [
                        {"name": str(train), "views": 1},
                        {"name": str(other), "views": 1},
                    ],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ContractError, match="deal group"):
            validate_training_views(merged)


def test_nested_counts_missing_cycles_corruption_and_empty(tmp_path) -> None:
    child = write_view_dir(tmp_path / "child", [make_training_view("g-child", "deal-child")])
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "child").mkdir()
    for item in child.iterdir():
        (nested / "child" / item.name).write_bytes(item.read_bytes())
    (nested / "manifest.json").write_text(
        json.dumps(
            {
                "schemaVersion": "literature-training-view/3",
                "views": 1,
                "blocks": [{"name": "child", "views": 1}],
            }
        ),
        encoding="utf-8",
    )
    assert validate_training_views(nested)["records"] == 1

    wrong = json.loads((nested / "manifest.json").read_text(encoding="utf-8"))
    wrong["views"] = 9
    (nested / "manifest.json").write_text(json.dumps(wrong), encoding="utf-8")
    with pytest.raises(ContractError, match="record count"):
        validate_training_views(nested)

    missing = tmp_path / "missing"
    missing.mkdir()
    (missing / "manifest.json").write_text(
        json.dumps(
            {
                "schemaVersion": "literature-training-view/3",
                "views": 1,
                "blocks": [{"name": "absent", "views": 1}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ContractError, match="missing"):
        validate_training_views(missing)

    cyclic = tmp_path / "cyclic"
    cyclic.mkdir()
    child = cyclic / "child"
    child.mkdir()
    (cyclic / "manifest.json").write_text(
        json.dumps(
            {
                "schemaVersion": "literature-training-view/3",
                "views": 1,
                "blocks": [{"name": "child", "views": 1}],
            }
        ),
        encoding="utf-8",
    )
    (child / "manifest.json").write_text(
        json.dumps(
            {
                "schemaVersion": "literature-training-view/3",
                "views": 1,
                "blocks": [{"name": "..", "views": 1}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ContractError, match="invalid|cyclic"):
        validate_training_views(cyclic)

    corrupt = tmp_path / "corrupt"
    corrupt.mkdir()
    (corrupt / "manifest.json").write_text("{", encoding="utf-8")
    with pytest.raises(ContractError, match="unreadable"):
        validate_training_views(corrupt)

    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "manifest.json").write_text(
        json.dumps(
            {
                "schemaVersion": "literature-training-view/3",
                "views": 0,
                "files": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ContractError, match="empty"):
        validate_training_views(empty)


def test_streaming_workers_match_single_worker(tmp_path) -> None:
    rows = [
        make_training_view("g-a", "deal-a"),
        make_training_view("g-b", "deal-b", split="validation"),
        make_training_view("g-c", "deal-c", split="test"),
    ]
    write_view_dir(tmp_path, rows)
    dataset = StreamingTrainingViews(tmp_path)
    dataset.validate()
    single = [view.decision_id for view in dataset]
    assert single == ["g-a-d0", "g-b-d0", "g-c-d0"]
    again = [view.decision_id for view in dataset]
    assert again == single
    streamed = [view.decision_id for view in StreamingTrainingViews(tmp_path)]
    assert streamed == single
