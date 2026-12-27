from __future__ import annotations

import json

import pytest
from literature_ai.contracts.actions import enumerate_legal_candidates
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.observation import parse_observation
from literature_ai.data.dataset import load_supervised_jsonl
from literature_ai.training.runner import main
from tests.helpers import make_observation
from tests.training.helpers import make_supervised_example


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
    examples = [make_supervised_example("g-train"), make_supervised_example("g-val")]
    dataset = tmp_path / "tiny.jsonl"
    lines = []
    for example in examples:
        lines.append(
            json.dumps(
                {
                    "gameId": example.game_id,
                    "observationIndex": example.observation_index,
                    "observation": example.observation,
                    "history": [],
                    "difficulty": example.difficulty,
                    "constraints": example.constraints.tolist(),
                    "trueOwners": example.true_owners.tolist(),
                    "unresolvedMask": example.unresolved_mask.tolist(),
                    "unknownOwnerMask": example.unknown_owner_mask.tolist(),
                    "rulesetId": example.ruleset_id,
                    "rulesetVersion": example.ruleset_version,
                    "schemaVersion": example.schema_version,
                }
            )
        )
    dataset.write_text("\n".join(lines) + "\n", encoding="utf-8")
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
    observation = make_observation()
    parsed = parse_observation(observation)
    candidates = [candidate.payload for candidate in enumerate_legal_candidates(parsed)]
    dataset = tmp_path / "demo.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "gameId": "demo",
                "observationIndex": 0,
                "observation": observation,
                "history": [],
                "difficulty": 100,
                "candidates": candidates,
                "selectedIndex": 0,
                "rulesetId": "literature-6p-v1.1",
                "rulesetVersion": "1.2",
                "schemaVersion": 1,
            }
        )
        + "\n",
        encoding="utf-8",
    )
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
