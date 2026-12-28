from __future__ import annotations

import gzip
import hashlib
import json
import random
from pathlib import Path

from literature_ai.contracts.errors import ContractError
from literature_ai.data.schema import ImitationExample, SupervisedExample
from literature_ai.data.training_view import TrainingViewExample, parse_training_view

SupervisedRecord = SupervisedExample | TrainingViewExample
ImitationRecord = ImitationExample | TrainingViewExample


class InMemorySupervisedDataset:
    def __init__(self, examples: list[SupervisedRecord]) -> None:
        self.examples = examples
        for example in examples:
            example.validate()

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> SupervisedRecord:
        return self.examples[index]

    def game_ids(self) -> set[str]:
        return {example.game_id for example in self.examples}

    def deal_group_ids(self) -> set[str]:
        groups = [getattr(example, "deal_group_id", None) for example in self.examples]
        if any(group is None or group == "" for group in groups):
            raise ContractError("split isolation requires dealGroupId on every example")
        return {str(group) for group in groups}


class InMemoryImitationDataset:
    def __init__(self, examples: list[ImitationRecord]) -> None:
        self.examples = examples
        for example in examples:
            example.validate()

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> ImitationRecord:
        return self.examples[index]

    def game_ids(self) -> set[str]:
        return {example.game_id for example in self.examples}

    def deal_group_ids(self) -> set[str]:
        groups = [example.deal_group_id for example in self.examples]
        if any(group is None or group == "" for group in groups):
            raise ContractError("imitation split isolation requires dealGroupId on every example")
        return {str(group) for group in groups}


def _open_text(path: Path):
    if path.suffix == ".gz" or path.name.endswith(".jsonl.gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("rt", encoding="utf-8")


def iter_training_views(path: str | Path):
    """Yield parsed views from one JSONL file, a gzip file, or a view directory."""
    root = Path(path)
    if not root.exists():
        raise ContractError(f"training views are missing: {root}")
    files: list[Path]
    if root.is_dir():
        manifest_path = root / "manifest.json"
        if not manifest_path.exists():
            raise ContractError("view directory has no manifest")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schemaVersion") != "literature-training-view/3":
            raise ContractError("view manifest is not literature-training-view/3")
        if "blocks" in manifest and "files" not in manifest:
            for block in manifest["blocks"]:
                yield from iter_training_views(root / block["name"])
            return
        files = [root / entry["path"] for entry in manifest.get("files", [])]
        expected = {entry["path"]: entry for entry in manifest.get("files", [])}
    else:
        files = [root]
        expected = {}
    seen: set[str] = set()
    games: dict[str, str] = {}
    deals: dict[str, str] = {}
    for file_path in files:
        if not file_path.exists():
            raise ContractError(f"view part is missing: {file_path}")
        digest = hashlib.sha256()
        rows = 0
        with _open_text(file_path) as handle:
            for line in handle:
                if not line.strip():
                    continue
                digest.update(line.encode("utf-8"))
                rows += 1
                view = parse_training_view(json.loads(line))
                if view.decision_id in seen:
                    raise ContractError(f"duplicate decision {view.decision_id}")
                seen.add(view.decision_id)
                previous_game = games.get(view.game_id)
                if previous_game is not None and previous_game != view.split:
                    raise ContractError(
                        f"game {view.game_id} crosses splits: {previous_game} and {view.split}"
                    )
                games[view.game_id] = view.split
                previous_deal = deals.get(view.deal_group_id)
                if previous_deal is not None and previous_deal != view.split:
                    raise ContractError(f"deal group {view.deal_group_id} crosses splits")
                deals[view.deal_group_id] = view.split
                yield view
        entry = expected.get(file_path.name)
        if entry is not None:
            if rows != entry["rows"]:
                raise ContractError(f"{file_path.name}: row count differs")
            if digest.hexdigest() != entry["contentSha256"]:
                raise ContractError(f"{file_path.name}: checksum differs")


def load_supervised_jsonl(path: str | Path, split: str | None = None) -> InMemorySupervisedDataset:
    examples = [
        view
        for view in iter_training_views(path)
        if (split is None or view.split == split) and view.metadata["eligibility"]["ownership"]
    ]
    if not examples:
        raise ContractError("supervised dataset is empty")
    return InMemorySupervisedDataset(examples)


def load_imitation_jsonl(path: str | Path, split: str | None = None) -> InMemoryImitationDataset:
    examples = []
    for view in iter_training_views(path):
        if split is not None and view.split != split:
            continue
        if not view.metadata["eligibility"]["imitation"]:
            continue
        if view.targets.get("action") is None:
            continue
        examples.append(view)
    if not examples:
        raise ContractError("demonstration dataset is empty")
    return InMemoryImitationDataset(examples)


def validate_view_isolation(path: str | Path) -> None:
    """Reject duplicate decisions and stored splits that cross games or deal groups."""
    for _view in iter_training_views(path):
        pass


def validate_game_split(
    train: InMemorySupervisedDataset,
    validation: InMemorySupervisedDataset,
) -> None:
    if len(train) == 0 or len(validation) == 0:
        raise ContractError("training and validation splits must both be nonempty")
    overlap = train.game_ids() & validation.game_ids()
    if overlap:
        raise ContractError(f"game-level split leakage: {sorted(overlap)}")
    group_overlap = train.deal_group_ids() & validation.deal_group_ids()
    if group_overlap:
        raise ContractError(f"deal-group split leakage: {sorted(group_overlap)}")


def split_supervised_by_game(
    dataset: InMemorySupervisedDataset,
    validation_fraction: float,
    seed: int,
) -> tuple[InMemorySupervisedDataset, InMemorySupervisedDataset]:
    recorded = [getattr(example, "split", None) for example in dataset.examples]
    if all(split in ("train", "validation", "test") for split in recorded):
        train_examples = [example for example in dataset.examples if example.split == "train"]
        validation_examples = [
            example for example in dataset.examples if example.split == "validation"
        ]
        if not train_examples or not validation_examples:
            raise ContractError("stored train and validation splits must both be nonempty")
        train = InMemorySupervisedDataset(train_examples)
        validation = InMemorySupervisedDataset(validation_examples)
        validate_game_split(train, validation)
        return train, validation
    if any(split is not None for split in recorded):
        raise ContractError("training views must carry the stored deal-group split")
    # Schema version 1 fixtures have no stored split. View data never takes this path.
    if validation_fraction <= 0.0 or validation_fraction >= 1.0:
        raise ContractError("validation fraction must be between 0 and 1")
    group_ids = sorted(dataset.deal_group_ids())
    if len(group_ids) < 2:
        raise ContractError("deal-group split requires at least two distinct deal groups")
    rng = random.Random(seed)
    shuffled = list(group_ids)
    rng.shuffle(shuffled)
    validation_count = max(1, int(round(len(shuffled) * validation_fraction)))
    validation_count = min(validation_count, len(shuffled) - 1)
    validation_ids = set(shuffled[:validation_count])
    train_examples = [
        example for example in dataset.examples if example.deal_group_id not in validation_ids
    ]
    validation_examples = [
        example for example in dataset.examples if example.deal_group_id in validation_ids
    ]
    train = InMemorySupervisedDataset(train_examples)
    validation = InMemorySupervisedDataset(validation_examples)
    validate_game_split(train, validation)
    return train, validation


def validate_imitation_split(
    train: InMemoryImitationDataset,
    validation: InMemoryImitationDataset,
) -> dict[str, object]:
    if len(train) == 0 or len(validation) == 0:
        raise ContractError("imitation training and validation splits must both be nonempty")
    overlap = train.game_ids() & validation.game_ids()
    if overlap:
        raise ContractError(f"imitation game-level split leakage: {sorted(overlap)}")
    group_overlap = train.deal_group_ids() & validation.deal_group_ids()
    if group_overlap:
        raise ContractError(f"imitation deal-group split leakage: {sorted(group_overlap)}")
    return {
        "trainGameIds": sorted(train.game_ids()),
        "validationGameIds": sorted(validation.game_ids()),
        "trainDealGroupIds": sorted(train.deal_group_ids()),
        "validationDealGroupIds": sorted(validation.deal_group_ids()),
        "dealGroupMetadata": "present",
    }


def validate_split_manifest(
    manifest: dict[str, object],
    train: InMemorySupervisedDataset,
    validation: InMemorySupervisedDataset,
) -> None:
    train_ids = set(manifest.get("trainGameIds", []))
    validation_ids = set(manifest.get("validationGameIds", []))
    if not train_ids or not validation_ids:
        raise ContractError("split manifest must list train and validation game IDs")
    if train_ids & validation_ids:
        raise ContractError("split manifest leaks games across train and validation")
    if train.game_ids() != train_ids or validation.game_ids() != validation_ids:
        raise ContractError("split manifest does not match the loaded datasets")
    validate_game_split(train, validation)
