"""Opens the training and validation records that a config asks for."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from literature_ai.contracts.errors import ContractError
from literature_ai.data.dataset import (
    validate_game_split,
    validate_imitation_split,
    validate_split_manifest,
)
from literature_ai.data.reader import ShardReader
from literature_ai.data.records import StreamedRecords, ViewIndex
from literature_ai.training.config import TrainingConfig
from literature_ai.training.observability import dataset_fingerprint


@dataclass
class TrainingData:
    train: StreamedRecords
    validation: StreamedRecords | None
    fingerprints: dict[str, str | None]
    # The games that training and validation really use, stored in checkpoints.
    split_report: dict[str, Any]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class DataPlan:
    """Which files a run needs. Their fingerprints are known before they are read."""

    config: TrainingConfig
    objective: str
    train_path: str
    validation_path: str | None
    fingerprints: dict[str, str | None]

    @classmethod
    def for_supervised(cls, config: TrainingConfig) -> DataPlan:
        if not config.dataset_path:
            raise ContractError(
                "supervised training requires datasetPath; no dataset was generated"
            )
        # One dataset can hold both splits.
        validation = config.validation_dataset_path or config.dataset_path
        return cls._plan(config, "ownership", config.dataset_path, validation)

    @classmethod
    def for_imitation(cls, config: TrainingConfig) -> DataPlan:
        if not config.demonstration_path:
            raise ContractError(
                "imitation requires demonstrationPath; no demonstrations were generated"
            )
        return cls._plan(
            config, "imitation", config.demonstration_path, config.validation_demonstration_path
        )

    @classmethod
    def _plan(
        cls, config: TrainingConfig, objective: str, train: str, validation: str | None
    ) -> DataPlan:
        fingerprints = {"training": dataset_fingerprint(train)}
        if validation is not None:
            same = validation == train
            fingerprints["validation"] = (
                fingerprints["training"] if same else dataset_fingerprint(validation)
            )
        return cls(config, objective, train, validation, fingerprints)

    @contextmanager
    def open(self) -> Iterator[TrainingData]:
        """Validate every record once, then select. Test records are never selected."""
        config = self.config
        # A persistent DataLoader resets its iterator on each call to iter().
        # Step-based validation can run while the training iterator is suspended,
        # so each split needs its own reader, even when both share one ViewIndex.
        with (
            ShardReader(config.data_workers, config.prefetch_chunks) as reader,
            ShardReader(config.data_workers, config.prefetch_chunks) as validation_reader,
        ):
            index = self._index(self.train_path, reader)
            keep = config.shuffle_buffer
            train = StreamedRecords(index, reader, "train", self.objective, keep)
            validation = None
            if self.validation_path is not None:
                if self.validation_path != self.train_path:
                    index = self._index(self.validation_path, validation_reader)
                validation = StreamedRecords(
                    index, validation_reader, "validation", self.objective, keep
                )
                # Checked before the limits, which could hide an overlap.
                self._check_isolation(train, validation)
            eligible = {"train": train, "validation": validation}
            mode = config.production.subset_mode
            train = train.limited(config.max_train_records, config.seed, mode)
            if validation is not None:
                validation = validation.limited(config.max_validation_records, config.seed, mode)
            for name, selected in (("train", train), ("validation", validation)):
                if selected is not None:
                    print(
                        f"{name}: {len(selected)} records selected of "
                        f"{len(eligible[name])} eligible and {selected.records_seen} read",
                        file=sys.stderr,
                    )
            yield TrainingData(
                train,
                validation,
                self.fingerprints,
                self._split_report(train, validation),
                self._metadata(train, validation),
            )

    def _index(self, path: str, reader: ShardReader) -> ViewIndex:
        cache_dir = self.config.production.validation_cache_dir
        if cache_dir is None:
            return ViewIndex(path, reader)
        index = ViewIndex(path, reader, cache_dir=cache_dir)
        state = "reused" if index.cached else "built"
        print(f"validation index {state}: {index.fingerprint}", file=sys.stderr)
        return index

    def _check_isolation(self, train: StreamedRecords, validation: StreamedRecords) -> None:
        if self.objective == "imitation":
            validate_imitation_split(train, validation)
            return
        validate_game_split(train, validation)
        if self.config.split_manifest_path:
            supplied = json.loads(Path(self.config.split_manifest_path).read_text("utf-8"))
            validate_split_manifest(supplied, train, validation)

    def _split_report(
        self, train: StreamedRecords, validation: StreamedRecords | None
    ) -> dict[str, Any]:
        if validation is None:
            return {"trainGameIds": sorted(train.game_ids())}
        if self.objective == "imitation":
            return validate_imitation_split(train, validation)
        return {
            "trainGameIds": sorted(train.game_ids()),
            "validationGameIds": sorted(validation.game_ids()),
        }

    def _metadata(
        self, train: StreamedRecords, validation: StreamedRecords | None
    ) -> dict[str, Any]:
        metadata = {
            # The index accepts no other schema.
            "datasetSchema": "literature-dataset/2",
            "trainingViewSchema": "literature-training-view/3",
            "datasetFingerprint": self.fingerprints["training"],
            "trainRecords": len(train),
            "trainRecordsEligible": train.records_eligible,
            "trainGames": len(train.game_ids()),
            f"{self.objective}RecordsSeen": train.records_seen,
            f"{self.objective}RecordsEligible": train.records_eligible,
        }
        if self.config.production.validation_cache_dir is not None:
            metadata["validationCacheReused"] = train.index.cached
        if validation is not None:
            metadata["validationRecords"] = len(validation)
            metadata["validationRecordsEligible"] = validation.records_eligible
            metadata["validationGames"] = len(validation.game_ids())
        return metadata
