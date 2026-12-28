from __future__ import annotations

import json

import pytest
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.observation import parse_observation
from literature_ai.data.dataset import load_supervised_jsonl
from literature_ai.training.runner import main
from tests.helpers import make_observation
from tests.training.view_helpers import make_training_view


def test_missing_dataset_fails_clearly(tmp_path) -> None:
    with pytest.raises(ContractError):
        load_supervised_jsonl(tmp_path / "missing.jsonl")


def test_supervised_runner_requires_dataset() -> None:
    with pytest.raises(ContractError):
        main(["--stage", "supervised", "--config", "configs/training/smoke.json"])


def test_runner_requires_explicit_stage() -> None:
    with pytest.raises(ContractError):
        main(["--config", "configs/training/smoke.json"])


def test_imitation_runner_requires_demonstrations() -> None:
    with pytest.raises(ContractError):
        main(["--stage", "imitation", "--config", "configs/training/smoke.json"])


def test_supervised_smoke_with_handwritten_fixture(tmp_path) -> None:
    dataset = tmp_path / "tiny.jsonl"
    dataset.write_text(
        "\n".join(
            json.dumps(row)
            for row in (
                make_training_view("g-train", "deal-train"),
                make_training_view("g-val", "deal-val", split="validation"),
            )
        )
        + "\n",
        encoding="utf-8",
    )
    config = {
        "schemaVersion": 1,
        "experimentId": "fixture",
        "stage": "supervised",
        "device": "cpu",
        "seed": 1,
        "datasetPath": str(dataset),
        "supervisedEpochs": 2,
        "batchSize": 1,
        "checkpointDir": str(tmp_path / "ckpt"),
        "logDir": str(tmp_path / "logs"),
        "maxDecisions": 4,
        "maxUpdates": 1,
        "maxGames": 1,
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    assert main(["--stage", "supervised", "--config", str(config_path)]) == 0


def test_privileged_observation_is_rejected() -> None:
    payload = make_observation()
    payload["hands"] = []
    with pytest.raises(ContractError):
        parse_observation(payload)


def test_imitation_fixture_can_clone_a_legal_action(tmp_path) -> None:
    dataset = tmp_path / "demo.jsonl"
    dataset.write_text(json.dumps(make_training_view("demo", "deal-demo")) + "\n", encoding="utf-8")
    config = {
        "schemaVersion": 1,
        "experimentId": "imitation-fixture",
        "stage": "imitation",
        "device": "cpu",
        "seed": 1,
        "demonstrationPath": str(dataset),
        "maxUpdates": 1,
        "batchSize": 1,
        "checkpointDir": str(tmp_path / "ckpt"),
        "logDir": str(tmp_path / "logs"),
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    assert main(["--stage", "imitation", "--config", str(config_path)]) == 0


def test_bounded_mappo_smoke(tmp_path) -> None:
    config = {
        "schemaVersion": 1,
        "experimentId": "mappo-smoke",
        "stage": "mappo",
        "device": "cpu",
        "seed": 3,
        "maxDecisions": 3,
        "maxUpdates": 1,
        "maxGames": 1,
        "maxTransitionsPerGame": 8,
        "ppoEpochs": 1,
        "batchSize": 2,
        "wallClockSeconds": 90,
        "checkpointDir": str(tmp_path / "ckpt"),
        "logDir": str(tmp_path / "logs"),
        "freezeBeliefEncoder": True,
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    assert main(["--stage", "mappo", "--config", str(config_path)]) == 0
    assert (tmp_path / "ckpt" / "mappo.pt").exists()
