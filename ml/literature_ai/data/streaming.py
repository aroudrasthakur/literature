from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from torch.utils.data import IterableDataset, get_worker_info

from literature_ai.contracts.errors import ContractError
from literature_ai.data.dataset import (
    _bundle_root_for,
    _child_path,
    dataset_stamp,
    iter_training_views,
    validate_training_views,
)
from literature_ai.data.training_view import TrainingViewExample


class StreamingTrainingViews(IterableDataset):
    """Yields each exported view once. Workers split files, not records."""

    def __init__(self, path: str | Path, split: str | None = None) -> None:
        self.path = Path(path)
        self.split = split
        self._validated_stamp: str | None = None

    def validate(self) -> dict[str, int]:
        report = validate_training_views(self.path)
        self._validated_stamp = dataset_stamp(self.path)
        return report

    def __iter__(self) -> Iterator[TrainingViewExample]:
        stamp = dataset_stamp(self.path)
        worker = get_worker_info()
        if self._validated_stamp is None:
            if worker is not None:
                raise ContractError(
                    "validate the training views once before starting DataLoader workers"
                )
            self.validate()
        elif self._validated_stamp != stamp:
            raise ContractError("training views changed after validation")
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
        bundle_root = _bundle_root_for(path, payload.get("blocks") or payload.get("sources"))
        return [_child_path(path, entry["path"], "file", bundle_root) for entry in payload["files"]]
    nested = payload.get("blocks") or payload.get("sources")
    if nested:
        files: list[Path] = []
        bundle_root = _bundle_root_for(path, nested)
        for block in nested:
            name = block.get("name") or block.get("path")
            files.extend(_view_files(_child_path(path, name, "block", bundle_root)))
        return files
    raise ContractError("view manifest lists neither files nor blocks")
