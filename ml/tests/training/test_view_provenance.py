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
