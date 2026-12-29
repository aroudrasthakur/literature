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
    def __init__(self, examples: list[SupervisedRecord], records_seen: int | None = None) -> None:
        self.examples = examples
        # Counts the records before the eligibility filter, when known.
        self.records_seen = records_seen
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
    def __init__(self, examples: list[ImitationRecord], records_seen: int | None = None) -> None:
        self.examples = examples
        # Counts the records before the eligibility filter, when known.
        self.records_seen = records_seen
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


class _ViewValidationState:
    def __init__(self) -> None:
        self.decisions: set[str] = set()
        self.games: dict[str, tuple[str, str]] = {}
        self.deals: dict[str, str] = {}
        self.visiting: set[str] = set()
        self.records = 0


def _read_manifest(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ContractError(f"view manifest is unreadable: {path}") from error
    if not isinstance(payload, dict):
        raise ContractError("view manifest must be an object")
    return payload


def _require_view_schema(manifest: dict) -> None:
    if manifest.get("schemaVersion") != "literature-training-view/3":
        raise ContractError("view manifest is not literature-training-view/3")
    dataset_schema = manifest.get("datasetSchema")
    if dataset_schema not in (None, "literature-dataset/2"):
        raise ContractError("view manifest is not literature-dataset/2")


def _child_path(root: Path, reference: object, kind: str) -> Path:
    if not isinstance(reference, str) or not reference or reference in {".", ".."}:
        raise ContractError(f"invalid {kind} reference")
    child = (root / reference).resolve()
    if not child.exists():
        raise ContractError(f"{kind} is missing: {reference}")
    return child


def iter_training_views(
    path: str | Path,
    state: _ViewValidationState | None = None,
    source: str | None = None,
):
    """Yield parsed views from one JSONL file, a gzip file, or a view directory."""
    root = Path(path)
    owned = state is None
    if state is None:
        state = _ViewValidationState()
    if not root.exists():
        raise ContractError(f"training views are missing: {root}")
    resolved = str(root.resolve())
    origin = source or resolved
    files: list[Path]
    expected: dict[str, dict]
    declared_views: int | None = None
    if root.is_dir():
        if resolved in state.visiting:
            raise ContractError(f"cyclic manifest reference: {root}")
        state.visiting.add(resolved)
        manifest_path = root / "manifest.json"
        if not manifest_path.exists():
            raise ContractError("view directory has no manifest")
        manifest = _read_manifest(manifest_path)
        _require_view_schema(manifest)
        declared_views = manifest.get("views")
        if declared_views is not None and (
            not isinstance(declared_views, int) or declared_views < 0
        ):
            raise ContractError("view manifest views must be a nonnegative integer")
        nested = manifest.get("blocks") or manifest.get("sources")
        if nested is not None and "files" not in manifest:
            if not isinstance(nested, list) or not nested:
                raise ContractError("view manifest lists no blocks")
            before = state.records
            seen_names: set[str] = set()
            for block in nested:
                if not isinstance(block, dict):
                    raise ContractError("invalid block reference")
                name = block.get("name") or block.get("path")
                if not isinstance(name, str) or not name:
                    raise ContractError("invalid block reference")
                if name in seen_names:
                    raise ContractError(f"duplicate block {name}")
                seen_names.add(name)
                child = _child_path(root, name, "block")
                child_before = state.records
                yield from iter_training_views(child, state, source=str(child))
                written = state.records - child_before
                if written == 0:
                    raise ContractError(f"empty block {name}")
                expected_block = block.get("views")
                if expected_block is not None and expected_block != written:
                    raise ContractError(f"{name}: record count differs")
            if declared_views is not None and state.records - before != declared_views:
                raise ContractError("aggregate record count differs")
            state.visiting.remove(resolved)
            return
        files = []
        expected = {}
        for entry in manifest.get("files", []):
            if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
                raise ContractError("invalid file reference")
            files.append(root / entry["path"])
            expected[entry["path"]] = entry
        if not files:
            raise ContractError("empty block")
    else:
        files = [root]
        expected = {}
    before = state.records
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
                if view.split not in ("train", "validation", "test"):
                    raise ContractError(f"invalid split {view.split}")
                if not view.deal_group_id:
                    raise ContractError("missing dealGroupId")
                if view.decision_id in state.decisions:
                    raise ContractError(f"duplicate decision {view.decision_id}")
                state.decisions.add(view.decision_id)
                previous_game = state.games.get(view.game_id)
                if previous_game is not None:
                    previous_split, previous_source = previous_game
                    if previous_split != view.split:
                        raise ContractError(
                            f"game {view.game_id} crosses splits: {previous_split} and {view.split}"
                        )
                    if previous_source != origin:
                        raise ContractError(f"duplicate game {view.game_id} across blocks")
                state.games[view.game_id] = (view.split, origin)
                previous_deal = state.deals.get(view.deal_group_id)
                if previous_deal is not None and previous_deal != view.split:
                    raise ContractError(f"deal group {view.deal_group_id} crosses splits")
                state.deals[view.deal_group_id] = view.split
                state.records += 1
                yield view
        entry = expected.get(file_path.name)
        if entry is not None:
            if rows != entry["rows"]:
                raise ContractError(f"{file_path.name}: row count differs")
            if digest.hexdigest() != entry["contentSha256"]:
                raise ContractError(f"{file_path.name}: checksum differs")
    written = state.records - before
    if root.is_dir() and written == 0:
        raise ContractError("empty block")
    if declared_views is not None and written != declared_views:
        raise ContractError("record count differs")
    if root.is_dir():
        state.visiting.discard(resolved)
    if owned:
        return


def validate_training_views(path: str | Path) -> dict[str, int]:
    """Validate one dataset, including nested manifests, without keeping records."""
    state = _ViewValidationState()
    for _view in iter_training_views(path, state):
        pass
    return {
        "records": state.records,
        "games": len(state.games),
        "dealGroups": len(state.deals),
        "decisions": len(state.decisions),
    }


def dataset_stamp(path: str | Path) -> str:
    """Hash manifests and listed shard identities so later changes are visible."""
    root = Path(path)
    digest = hashlib.sha256()

    def visit(current: Path) -> None:
        if current.is_file():
            digest.update(current.name.encode("utf-8"))
            digest.update(str(current.stat().st_size).encode("utf-8"))
            digest.update(str(int(current.stat().st_mtime_ns)).encode("utf-8"))
            return
        manifest_path = current / "manifest.json"
        if not manifest_path.exists():
            raise ContractError("view directory has no manifest")
        text = manifest_path.read_text(encoding="utf-8")
        digest.update(text.encode("utf-8"))
        manifest = _read_manifest(manifest_path)
        nested = manifest.get("blocks") or manifest.get("sources")
        if nested is not None and "files" not in manifest:
            for block in nested:
                name = block.get("name") or block.get("path")
                visit(_child_path(current, name, "block"))
            return
        for entry in manifest.get("files", []):
            file_path = current / entry["path"]
            if not file_path.exists():
                raise ContractError(f"view part is missing: {file_path}")
            digest.update(entry["path"].encode("utf-8"))
            digest.update(str(entry.get("contentSha256", "")).encode("utf-8"))
            digest.update(str(file_path.stat().st_size).encode("utf-8"))
            digest.update(str(int(file_path.stat().st_mtime_ns)).encode("utf-8"))

    visit(root)
    return digest.hexdigest()


Splits = str | tuple[str, ...] | None


def _iter_split(path: str | Path, split: Splits):
    """Yield the views of the wanted splits. Every record is still read and checked."""
    wanted = (split,) if isinstance(split, str) else split
    for view in iter_training_views(path):
        if wanted is None or view.split in wanted:
            yield view


def _ownership_eligible(view: TrainingViewExample) -> bool:
    """A record in which every remaining card is the actor's own has nothing to predict."""
    return view.metadata["eligibility"]["ownership"] and bool(view.unknown_mask.any())


def _imitation_eligible(view: TrainingViewExample) -> bool:
    return view.metadata["eligibility"]["imitation"] and view.targets.get("action") is not None


def load_supervised_jsonl(path: str | Path, split: Splits = None) -> InMemorySupervisedDataset:
    """Load ownership records. Without `split` this includes held-out test records."""
    examples = []
    records_seen = 0
    for view in _iter_split(path, split):
        records_seen += 1
        if _ownership_eligible(view):
            examples.append(view)
    if not examples:
        raise ContractError(f"supervised dataset is empty{_split_label(split)}")
    return InMemorySupervisedDataset(examples, records_seen)


def load_imitation_jsonl(path: str | Path, split: Splits = None) -> InMemoryImitationDataset:
    """Load demonstrations. Without `split` this includes held-out test records."""
    examples = []
    records_seen = 0
    for view in _iter_split(path, split):
        records_seen += 1
        if _imitation_eligible(view):
            examples.append(view)
    if not examples:
        raise ContractError(f"demonstration dataset is empty{_split_label(split)}")
    return InMemoryImitationDataset(examples, records_seen)


def _split_label(split: Splits) -> str:
    wanted = (split,) if isinstance(split, str) else split
    return f" for split {' or '.join(wanted)}" if wanted else ""


def require_records(
    examples: list[SupervisedRecord] | list[ImitationRecord], split: str, objective: str
) -> None:
    """The last check before optimization or model selection.

    Schema version 1 fixtures carry neither a split nor eligibility flags.
    """
    eligible = {"ownership": _ownership_eligible, "imitation": _imitation_eligible}[objective]
    for example in examples:
        if not isinstance(example, TrainingViewExample):
            continue
        if example.split != split:
            raise ContractError(
                f"{objective} {split} data contains a record from the {example.split} split"
            )
        if not eligible(example):
            raise ContractError(f"{objective} {split} data contains an ineligible record")


def validate_view_isolation(path: str | Path) -> None:
    """Reject duplicate decisions and stored splits that cross games or deal groups."""
    validate_training_views(path)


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
