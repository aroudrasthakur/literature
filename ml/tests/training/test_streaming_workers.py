from __future__ import annotations

import os

from literature_ai.contracts.errors import ContractError
from literature_ai.data.streaming import StreamingTrainingViews
from tests.training.view_helpers import make_training_view
from tests.training.view_io import write_view_dir
from torch.utils.data import DataLoader


def _collate(batch):
    return [item.decision_id for item in batch]


def test_dataloader_workers_do_not_duplicate_or_drop_records(tmp_path) -> None:
    rows = [make_training_view(f"g-{index}", f"deal-{index}", split="train") for index in range(6)]
    write_view_dir(tmp_path / "block-a", rows[:3])
    write_view_dir(tmp_path / "block-b", rows[3:])
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "block-a").mkdir()
    (nested / "block-b").mkdir()
    for name in ("block-a", "block-b"):
        for item in (tmp_path / name).iterdir():
            (nested / name / item.name).write_bytes(item.read_bytes())
    (nested / "manifest.json").write_text(
        __import__("json").dumps(
            {
                "schemaVersion": "literature-training-view/3",
                "datasetSchema": "literature-dataset/2",
                "views": 6,
                "blocks": [
                    {"name": "block-a", "views": 3},
                    {"name": "block-b", "views": 3},
                ],
            }
        ),
        encoding="utf-8",
    )
    dataset = StreamingTrainingViews(nested, split="train")
    dataset.validate()
    single = [view.decision_id for view in dataset]
    loader = DataLoader(
        dataset,
        batch_size=2,
        num_workers=2,
        collate_fn=_collate,
    )
    found: list[str] = []
    for batch in loader:
        found.extend(batch)
    assert sorted(found) == sorted(single)
    assert len(found) == len(set(found))


def test_changed_source_after_validation_is_rejected(tmp_path) -> None:
    write_view_dir(tmp_path, [make_training_view("g-a", "deal-a")])
    dataset = StreamingTrainingViews(tmp_path)
    dataset.validate()
    (tmp_path / "part-00000.jsonl").write_text("{}\n", encoding="utf-8")
    try:
        list(dataset)
        raise AssertionError("changed source was accepted")
    except ContractError as error:
        assert "changed after validation" in str(error)


def test_worker_count_may_exceed_shards(tmp_path) -> None:
    write_view_dir(tmp_path, [make_training_view("g-a", "deal-a")])
    dataset = StreamingTrainingViews(tmp_path)
    dataset.validate()
    loader = DataLoader(dataset, batch_size=1, num_workers=3, collate_fn=_collate)
    found = [item for batch in loader for item in batch]
    assert found == ["g-a-d0"]
    _ = os.cpu_count()
