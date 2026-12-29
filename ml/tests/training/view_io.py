from __future__ import annotations

import hashlib
import json
from pathlib import Path


def write_view_dir(path: Path, rows: list[dict], split: str = "all") -> Path:
    path.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row) + "\n" for row in rows)
    part = path / "part-00000.jsonl"
    part.write_text(text, encoding="utf-8")
    (path / "manifest.json").write_text(
        json.dumps(
            {
                "schemaVersion": "literature-training-view/3",
                "datasetSchema": "literature-dataset/2",
                "split": split,
                "views": len(rows),
                "files": [
                    {
                        "path": part.name,
                        "rows": len(rows),
                        "contentSha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return path
