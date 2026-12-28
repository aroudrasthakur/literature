from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from torch.utils.data import IterableDataset, get_worker_info

from literature_ai.contracts.errors import ContractError
from literature_ai.data.dataset import iter_training_views, validate_view_isolation
from literature_ai.data.training_view import TrainingViewExample


class StreamingTrainingViews(IterableDataset):
    """Yields each exported view once. Workers split files, not records."""

    def __init__(self, path: str | Path, split: str | None = None) -> None:
        self.path = Path(path)
        self.split = split

    def __iter__(self) -> Iterator[TrainingViewExample]:
        validate_view_isolation(self.path)
        worker = get_worker_info()
        files = _view_files(self.path)
        if worker is not None:
            files = files[worker.id :: worker.num_workers]
        seen: set[str] = set()
        for file_path in files:
            for view in iter_training_views(file_path):
                if self.split is not None and view.split != self.split:
                    continue
                if view.decision_id in seen:
                    raise ContractError(f"duplicate decision {view.decision_id}")
                seen.add(view.decision_id)
                yield view


def _view_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise ContractError(f"training views are missing: {path}")
    manifest = path / "manifest.json"
    if not manifest.exists():
        raise ContractError("view directory has no manifest")
    import json

    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if "files" in payload:
        return [path / entry["path"] for entry in payload["files"]]
    if "blocks" in payload:
        files: list[Path] = []
        for block in payload["blocks"]:
            files.extend(_view_files(path / block["name"]))
        return files
    raise ContractError("view manifest lists neither files nor blocks")
