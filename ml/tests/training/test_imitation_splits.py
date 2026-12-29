from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from literature_ai.contracts.errors import ContractError
from literature_ai.data.dataset import load_imitation_jsonl
from literature_ai.training import runner
from literature_ai.training.config import TrainingConfig
from tests.training.view_helpers import make_training_view


def _write_mixed(path) -> None:
    rows = [
        make_training_view("train-game", "deal-train", split="train"),
        make_training_view("val-game", "deal-val", split="validation"),
        make_training_view("test-game", "deal-test", split="test"),
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def test_imitation_optimizer_sees_only_training_records(tmp_path, monkeypatch) -> None:
    dataset = tmp_path / "mixed.jsonl"
    _write_mixed(dataset)
    seen: dict[str, list[str]] = {"train": [], "validation": []}

    def fake_train(policy, examples, config, device, resume_state=None):
        seen["train"] = [example.game_id for example in examples]
        return {
            "mean_loss": 0.0,
            "optimizer": None,
            "epoch": 0,
            "minibatch": 0,
            "losses": [],
            "shuffleRng": None,
        }

    def fake_eval(policy, examples, device):
        seen["validation"] = [example.game_id for example in examples]
        return {"validation_nll": 0.0}

    monkeypatch.setattr(runner, "configure_runtime", lambda config: None)
    monkeypatch.setattr(runner, "resolve_device", lambda config: "cpu")
    monkeypatch.setattr(
        runner,
        "_load_stage_policy",
        lambda config: (SimpleNamespace(config=None), {}, None),
    )
    monkeypatch.setattr(runner, "train_behavior_cloning", fake_train)
    monkeypatch.setattr(runner, "evaluate_behavior_cloning", fake_eval)
    monkeypatch.setattr(runner, "save_training_checkpoint", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner, "capture_rng_state", lambda: {})

    config = TrainingConfig.from_dict(
        {
            "schemaVersion": 1,
            "experimentId": "split-proof",
            "stage": "imitation",
            "device": "cpu",
            "seed": 1,
            "demonstrationPath": str(dataset),
            "validationDemonstrationPath": str(dataset),
            "checkpointDir": str(tmp_path / "ckpt"),
            "logDir": str(tmp_path / "logs"),
            "allowRandomInit": True,
            "allowOverwrite": True,
        }
    )
    runner.run_imitation(config)
    assert seen["train"] == ["train-game"]
    assert seen["validation"] == ["val-game"]
    assert "test-game" not in seen["train"]
    assert "test-game" not in seen["validation"]


def test_explicit_split_conflict_and_holdout_fail(tmp_path) -> None:
    leaked = tmp_path / "leaked.jsonl"
    train = make_training_view("same", "deal-shared", split="train")
    validation = make_training_view("same", "deal-shared", split="validation")
    validation["decisionId"] = "same-d1"
    leaked.write_text(json.dumps(train) + "\n" + json.dumps(validation) + "\n", encoding="utf-8")
    with pytest.raises(ContractError, match="crosses splits"):
        load_imitation_jsonl(leaked, split="train")

    holdout = make_training_view("holdout", "deal-holdout")
    holdout["split"] = "tactical_holdout"
    path = tmp_path / "holdout.jsonl"
    path.write_text(json.dumps(holdout) + "\n", encoding="utf-8")
    with pytest.raises(ContractError, match="tactical_holdout"):
        load_imitation_jsonl(path, split="train")
