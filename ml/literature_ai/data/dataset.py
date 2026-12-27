from __future__ import annotations

import json
from pathlib import Path

from literature_ai.contracts.errors import ContractError
from literature_ai.data.schema import (
    ImitationExample,
    SupervisedExample,
    example_from_mapping,
    imitation_from_mapping,
)


class InMemorySupervisedDataset:
    def __init__(self, examples: list[SupervisedExample]) -> None:
        self.examples = examples
        for example in examples:
            example.validate()

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> SupervisedExample:
        return self.examples[index]

    def game_ids(self) -> set[str]:
        return {example.game_id for example in self.examples}


class InMemoryImitationDataset:
    def __init__(self, examples: list[ImitationExample]) -> None:
        self.examples = examples
        for example in examples:
            example.validate()

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> ImitationExample:
        return self.examples[index]


def load_supervised_jsonl(path: str | Path) -> InMemorySupervisedDataset:
    file_path = Path(path)
    if not file_path.exists():
        raise ContractError(f"supervised dataset is missing: {file_path}")
    examples = []
    for line in file_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            examples.append(example_from_mapping(json.loads(line)))
    if not examples:
        raise ContractError("supervised dataset is empty")
    return InMemorySupervisedDataset(examples)


def load_imitation_jsonl(path: str | Path) -> InMemoryImitationDataset:
    file_path = Path(path)
    if not file_path.exists():
        raise ContractError(f"demonstration dataset is missing: {file_path}")
    examples = []
    for line in file_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            examples.append(imitation_from_mapping(json.loads(line)))
    if not examples:
        raise ContractError("demonstration dataset is empty")
    return InMemoryImitationDataset(examples)


def validate_game_split(
    train: InMemorySupervisedDataset,
    validation: InMemorySupervisedDataset,
) -> None:
    overlap = train.game_ids() & validation.game_ids()
    if overlap:
        raise ContractError(f"game-level split leakage: {sorted(overlap)}")
