from __future__ import annotations

import gzip
import hashlib
import json

from literature_ai.data.dataset import iter_training_views
from literature_ai.data.streaming import StreamingTrainingViews
from tests.training.view_helpers import make_training_view


def test_gzip_view_directory_streams_without_duplicates(tmp_path) -> None:
    rows = [
        make_training_view("g-train", "deal-a"),
        make_training_view("g-val", "deal-b", split="validation"),
    ]
    text = "".join(json.dumps(row) + "\n" for row in rows)
    part = tmp_path / "part-00000.jsonl.gz"
    with gzip.open(part, "wt", encoding="utf-8") as handle:
        handle.write(text)
    manifest = {
        "schemaVersion": "literature-training-view/3",
        "datasetSchema": "literature-dataset/2",
        "split": "all",
        "views": 2,
        "files": [
            {
                "path": part.name,
                "rows": 2,
                "contentSha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            }
        ],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    loaded = list(iter_training_views(tmp_path))
    assert [view.decision_id for view in loaded] == ["g-train-d0", "g-val-d0"]
    streamed = list(StreamingTrainingViews(tmp_path))
    assert [view.decision_id for view in streamed] == ["g-train-d0", "g-val-d0"]


def test_checksum_mismatch_is_rejected(tmp_path) -> None:
    row = make_training_view()
    text = json.dumps(row) + "\n"
    part = tmp_path / "part-00000.jsonl.gz"
    with gzip.open(part, "wt", encoding="utf-8") as handle:
        handle.write(text)
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "schemaVersion": "literature-training-view/3",
                "datasetSchema": "literature-dataset/2",
                "files": [
                    {
                        "path": part.name,
                        "rows": 1,
                        "contentSha256": "0" * 64,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    try:
        list(iter_training_views(tmp_path))
        raise AssertionError("bad checksum was accepted")
    except Exception as error:
        assert "checksum" in str(error)
