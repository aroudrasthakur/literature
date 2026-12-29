from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from torch.utils.data import IterableDataset, get_worker_info

from literature_ai.contracts.errors import ContractError
from literature_ai.data.dataset import (
    dataset_stamp,
    iter_training_views,
    plan_shards,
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
    return [Path(shard.path) for shard in plan_shards(path).shards]
