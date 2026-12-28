from __future__ import annotations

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


def load_supervised_jsonl(path: str | Path) -> InMemorySupervisedDataset:
    file_path = Path(path)
    if not file_path.exists():
        raise ContractError(f"supervised dataset is missing: {file_path}")
    examples = []
    for line in file_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            examples.append(parse_training_view(json.loads(line)))
    if not examples:
        raise ContractError("supervised dataset is empty")
    return InMemorySupervisedDataset(examples)


def load_imitation_jsonl(path: str | Path) -> InMemoryImitationDataset:
    file_path = Path(path)
    if not file_path.exists():
        raise ContractError(f"demonstration dataset is missing: {file_path}")
    examples = []
    for line in file_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        view = parse_training_view(json.loads(line))
        if view.targets.get("action") is None:
            continue
        examples.append(view)
    if not examples:
        raise ContractError("demonstration dataset is empty")
    return InMemoryImitationDataset(examples)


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
