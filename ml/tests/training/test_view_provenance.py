from __future__ import annotations

import gzip
import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import pytest
from literature_ai.contracts.errors import ContractError
from literature_ai.data import compatibility
from literature_ai.data.dataset import (
    COMPATIBLE_GENERATOR_SOURCE_HASHES,
    _canonical_json,
    _collect_shard_identities,
    _sha256_text,
    iter_training_views,
    load_imitation_jsonl,
    load_supervised_jsonl,
    validate_training_views,
)
from literature_ai.data.reader import ShardReader
from literature_ai.data.records import ViewIndex
from literature_ai.data.streaming import StreamingTrainingViews
from literature_ai.data.validate_views import validate
from literature_ai.training.config import TrainingConfig
from literature_ai.training.data_plan import DataPlan
from tests.training.view_helpers import make_training_view
from tests.training.view_io import write_view_dir

VERSIONS = {
    "engineSourceHash": "a" * 64,
    "rulesetId": "literature",
    "rulesetVersion": "1",
    "generatorVersion": "0.6.0",
    "generatorSourceHash": "b" * 64,
    "streamVersion": "1",
    "memoryVersion": "symbolic-v1.1",
    "beliefProvider": "symbolic/1.1",
}


def _write_provenance(directory: Path, **overrides: object) -> None:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    deals = overrides.pop("deals", None)
    if deals is None:
        deals = [
            {
                "gameId": "g-left",
                "dealGroupId": "deal-left",
                "split": "train",
                "fingerprint": "c" * 64,
                "relatedDealKey": "d" * 64,
            }
        ]
    payload = {
        "schemaVersion": "literature-view-provenance/1",
        "datasetSchema": "literature-dataset/2",
        "trainingViewSchema": "literature-training-view/3",
        "eligibilityContract": "literature-imitation-eligibility/1",
        "split": manifest.get("split", "all"),
        "views": manifest["views"],
        "sourceManifestSha256": "e" * 64,
        "versions": VERSIONS,
        "deals": deals,
    }
    payload.update(overrides)
    binding = {
        "datasetSchema": payload["datasetSchema"],
        "deals": sorted(payload["deals"], key=lambda item: str(item.get("gameId"))),
        "eligibilityContract": payload["eligibilityContract"],
        "exportManifestSha256": _sha256_text(
            (directory / "manifest.json").read_text(encoding="utf-8")
        ),
        "schemaVersion": payload["schemaVersion"],
        "shards": _collect_shard_identities(directory),
        "sourceManifestSha256": payload["sourceManifestSha256"],
        "split": payload["split"],
        "trainingViewSchema": payload["trainingViewSchema"],
        "versions": {field: payload["versions"][field] for field in VERSIONS},
        "views": payload["views"],
    }
    payload["integritySha256"] = _sha256_text(_canonical_json(binding))
    (directory / "restricted-provenance.json").write_text(
        json.dumps(payload),
        encoding="utf-8",
    )


def test_view_dir_without_provenance_still_validates(tmp_path: Path) -> None:
    write_view_dir(tmp_path / "views", [make_training_view("g-left", "deal-left")])
    report = validate_training_views(tmp_path / "views")
    assert report["records"] == 1


def test_valid_provenance_sidecar(tmp_path: Path) -> None:
    directory = write_view_dir(tmp_path / "views", [make_training_view("g-left", "deal-left")])
    _write_provenance(directory)
    report = validate_training_views(directory)
    assert report["games"] == 1


def test_missing_and_modified_provenance(tmp_path: Path) -> None:
    directory = write_view_dir(tmp_path / "views", [make_training_view("g-left", "deal-left")])
    _write_provenance(directory, schemaVersion="literature-view-provenance/0")
    with pytest.raises(ContractError, match="unsupported provenance version"):
        validate_training_views(directory)

    _write_provenance(directory)
    sidecar = json.loads((directory / "restricted-provenance.json").read_text(encoding="utf-8"))
    sidecar["views"] = 2
    (directory / "restricted-provenance.json").write_text(json.dumps(sidecar), encoding="utf-8")
    with pytest.raises(ContractError, match="incorrect record count"):
        validate_training_views(directory)


def test_provenance_game_cross_checks(tmp_path: Path) -> None:
    directory = write_view_dir(tmp_path / "views", [make_training_view("g-left", "deal-left")])
    _write_provenance(
        directory,
        deals=[
            {
                "gameId": "g-left",
                "dealGroupId": "wrong-deal",
                "split": "train",
                "fingerprint": "c" * 64,
                "relatedDealKey": "d" * 64,
            }
        ],
    )
    with pytest.raises(ContractError, match="deal-group"):
        validate_training_views(directory)


def _deal(game_id: str, deal_id: str, split: str = "train") -> dict:
    return {
        "gameId": game_id,
        "dealGroupId": deal_id,
        "split": split,
        "fingerprint": "c" * 64,
        "relatedDealKey": "d" * 64,
    }


def _bundle(root: Path, left_hash: str, right_hash: str, right_split: str = "train") -> Path:
    root.mkdir(parents=True)
    left = write_view_dir(root / "source-00000", [make_training_view("g-left", "deal-left")])
    right_row = make_training_view("g-right", "deal-right", split=right_split)
    right_row["decisionId"] = "decision-right"
    right = write_view_dir(root / "source-00001", [right_row])
    left_versions = {**VERSIONS, "generatorSourceHash": left_hash}
    right_versions = {**VERSIONS, "generatorSourceHash": right_hash}
    left_deal = _deal("g-left", "deal-left")
    right_deal = _deal("g-right", "deal-right", right_split)
    _write_provenance(left, versions=left_versions, deals=[left_deal])
    _write_provenance(right, versions=right_versions, deals=[right_deal])
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "schemaVersion": "literature-training-view/3",
                "datasetSchema": "literature-dataset/2",
                "split": "all",
                "views": 2,
                "blocks": [
                    {"name": "source-00000", "views": 1},
                    {"name": "source-00001", "views": 1},
                ],
            }
        ),
        encoding="utf-8",
    )
    _write_provenance(root, versions=left_versions, deals=[left_deal, right_deal])
    return root


def test_nested_provenance_accepts_approved_mixed_hashes(tmp_path: Path) -> None:
    from literature_ai.data.dataset import COMPATIBLE_GENERATOR_SOURCE_HASHES
    from literature_ai.data.validate_views import validate

    left_hash, right_hash = sorted(COMPATIBLE_GENERATOR_SOURCE_HASHES)
    bundle = _bundle(tmp_path / "bundle", left_hash, right_hash, "test")
    assert validate_training_views(bundle)["records"] == 2
    single = validate(str(bundle))
    parallel = validate(str(bundle), workers=2)
    assert single["records"] == parallel["records"] == 2
    assert parallel["splits"] == {"train": 1, "test": 1}


def test_nested_provenance_rejects_unknown_or_incompatible_versions(tmp_path: Path) -> None:
    from literature_ai.data.dataset import COMPATIBLE_GENERATOR_SOURCE_HASHES

    left_hash, right_hash = sorted(COMPATIBLE_GENERATOR_SOURCE_HASHES)
    unknown = _bundle(tmp_path / "unknown", left_hash, "0" * 64)
    with pytest.raises(ContractError, match="generatorSourceHash"):
        validate_training_views(unknown)

    engine = _bundle(tmp_path / "engine", left_hash, right_hash)
    _write_provenance(
        engine / "source-00001",
        versions={**VERSIONS, "generatorSourceHash": right_hash, "engineSourceHash": "1" * 64},
        deals=[_deal("g-right", "deal-right")],
    )
    with pytest.raises(ContractError, match="engineSourceHash"):
        validate_training_views(engine)


# Every way of reading a whole dataset


def _index(workers: int) -> Callable[[Path], None]:
    def read(path: Path) -> None:
        with ShardReader(workers) as reader:
            ViewIndex(path, reader)

    return read


def _supervised_plan(path: Path) -> None:
    with DataPlan.for_supervised(TrainingConfig(dataset_path=str(path))).open():
        pass


def _imitation_plan(path: Path) -> None:
    config = TrainingConfig(
        stage="imitation",
        demonstration_path=str(path),
        validation_demonstration_path=str(path),
        # A limit must not hide a problem in the records that it leaves out.
        max_train_records=1,
    )
    with DataPlan.for_imitation(config).open():
        pass


LOADERS: dict[str, Callable[[Path], object]] = {
    "index": _index(0),
    "index with workers": _index(2),
    "supervised training": _supervised_plan,
    "imitation training": _imitation_plan,
    "supervised in memory": lambda path: load_supervised_jsonl(path, "train"),
    "imitation in memory": lambda path: load_imitation_jsonl(path, "train"),
    "iteration": lambda path: list(iter_training_views(path)),
    "torch dataset": lambda path: list(StreamingTrainingViews(path)),
    "validation": validate_training_views,
    "command": lambda path: validate(str(path)),
    "command with workers": lambda path: validate(str(path), workers=2),
}

LEFT_HASH, RIGHT_HASH = sorted(COMPATIBLE_GENERATOR_SOURCE_HASHES)
LEFT, RIGHT = _deal("g-left", "deal-left"), _deal("g-right", "deal-right", "validation")
ROOT_VERSIONS = {**VERSIONS, "generatorSourceHash": LEFT_HASH}


def _rewrite(root: Path, **changes: object) -> None:
    options: dict = {"versions": ROOT_VERSIONS, "deals": [LEFT, RIGHT], **changes}
    _write_provenance(root, **options)


def _tampered(root: Path) -> None:
    sidecar = root / "restricted-provenance.json"
    text = sidecar.read_text(encoding="utf-8")
    sidecar.write_text(text.replace("c" * 64, "a" * 64), encoding="utf-8")


DAMAGE: dict[str, tuple[Callable[[Path], None], str]] = {
    "deal group": (
        lambda root: _rewrite(root, deals=[{**LEFT, "dealGroupId": "other"}, RIGHT]),
        "incorrect deal-group assignment for g-left",
    ),
    "split": (
        lambda root: _rewrite(root, deals=[LEFT, {**RIGHT, "split": "test"}]),
        "incorrect split assignment for g-right",
    ),
    "missing game": (
        lambda root: _rewrite(root, deals=[LEFT]),
        "actual game missing from provenance: g-right",
    ),
    "unknown game": (
        lambda root: _rewrite(root, deals=[LEFT, RIGHT, _deal("g-none", "deal-none")]),
        "unexpected provenance game g-none",
    ),
    "record count": (lambda root: _rewrite(root, views=3), "incorrect record count"),
    "integrity": (_tampered, "provenance integrity binding differs"),
    "unreadable": (
        lambda root: (root / "restricted-provenance.json").write_text("{", encoding="utf-8"),
        "view provenance is unreadable",
    ),
    "nested block": (
        lambda root: _tampered(root / "source-00001"),
        "provenance integrity binding differs",
    ),
    "nested version": (
        lambda root: _write_provenance(
            root / "source-00001",
            versions={**ROOT_VERSIONS, "engineSourceHash": "1" * 64},
            deals=[RIGHT],
        ),
        "conflicting nested provenance engineSourceHash",
    ),
}


@pytest.mark.parametrize("loader", LOADERS)
def test_every_loader_accepts_valid_provenance(tmp_path: Path, loader: str) -> None:
    LOADERS[loader](_bundle(tmp_path / "bundle", LEFT_HASH, RIGHT_HASH, "validation"))


@pytest.mark.parametrize("damage", DAMAGE)
@pytest.mark.parametrize("loader", LOADERS)
def test_every_loader_refuses_wrong_provenance(tmp_path: Path, loader: str, damage: str) -> None:
    bundle = _bundle(tmp_path / "bundle", LEFT_HASH, RIGHT_HASH, "validation")
    change, message = DAMAGE[damage]
    change(bundle)
    with pytest.raises(ContractError, match=message):
        LOADERS[loader](bundle)


@pytest.mark.parametrize("loader", LOADERS)
def test_a_game_cannot_have_two_deal_groups(tmp_path: Path, loader: str) -> None:
    """Also when its records are in different files, which workers read separately."""
    rows = [make_training_view("g-left", deal) for deal in ("deal-left", "deal-other")]
    rows[1]["decisionId"] = "decision-other"
    directory = write_view_dir(tmp_path / "views", rows)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    manifest["files"] = []
    for number, row in enumerate(rows):
        text = json.dumps(row) + "\n"
        name = f"part-{number:05}.jsonl"
        (directory / name).write_text(text, encoding="utf-8", newline="\n")
        manifest["files"].append(
            {
                "path": name,
                "rows": 1,
                "contentSha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            }
        )
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ContractError, match="game g-left has conflicting deal groups"):
        LOADERS[loader](directory)


def test_the_compatibility_check_runs_on_a_bundle(tmp_path: Path) -> None:
    """It reads through the shared shard plan, and scores with the training losses."""
    root = tmp_path / "bundle"
    blocks = []
    for number, split in enumerate(("train", "validation", "test")):
        row = make_training_view(f"g-{split}", f"deal-{split}", split=split)
        directory = write_view_dir(root / f"block-{number}", [row])
        part = directory / "part-00000.jsonl"
        (directory / "part-00000.jsonl.gz").write_bytes(gzip.compress(part.read_bytes()))
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        manifest["files"][0]["path"] = "part-00000.jsonl.gz"
        (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        blocks.append({"name": directory.name, "views": 1})
    manifest = {"schemaVersion": "literature-training-view/3", "views": 3, "blocks": blocks}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    report = compatibility.check(str(root))
    assert report["shards"] == 3
    assert report["streamedRecords"] == 1
    assert report["samples"] == report["imitationSamples"] == 3
    assert report["weightsUnchanged"] is True
