from __future__ import annotations

import json
from pathlib import Path

import pytest
from literature_ai.contracts.errors import ContractError
from literature_ai.data.dataset import (
    _canonical_json,
    _collect_shard_identities,
    _sha256_text,
    validate_training_views,
)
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
