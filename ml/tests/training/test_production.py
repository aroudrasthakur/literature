"""Optional features for long training runs."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from literature_ai.contracts.errors import ContractError
from literature_ai.data import validation_cache
from literature_ai.data.encoding import collate_demonstrations, encode_view
from literature_ai.data.reader import ShardReader
from literature_ai.data.records import StreamedRecords, ViewIndex
from literature_ai.data.training_view import parse_training_view
from literature_ai.training import imitation, runner, session
from literature_ai.training.checkpoints import (
    latest_recovery_checkpoint,
    load_training_checkpoint,
    recovery_checkpoints,
)
from literature_ai.training.config import TrainingConfig
from literature_ai.training.heldout import evaluate_heldout
from literature_ai.training.persistence import (
    FilesystemStore,
    RemoteBackup,
    create_bundle,
    discover_bundles,
    restore_bundle,
    verify_bundle,
)
from literature_ai.training.precision import learning_rate_factor, resolve_precision
from literature_ai.training.production import ProductionConfig
from tests.training.observability_helpers import read_rows, read_summary
from tests.training.test_checkpoint_resume import RUN, assert_same, config_for, final_state
from tests.training.test_record_streaming import make_rows, write_blocks
from tests.training.test_training_correctness import small_policy

MODEL = "configs/model/small.json"


@pytest.fixture(scope="module")
def views(tmp_path_factory) -> Path:
    blocks = [
        make_rows("a", 3, per_game=4) + make_rows("v", 1, "validation", per_game=4),
        make_rows("b", 3, per_game=4) + make_rows("x", 1, "test", per_game=4),
    ]
    return write_blocks(tmp_path_factory.mktemp("views"), blocks)


def production_config(folder: Path, stage: str, views: Path, **settings) -> TrainingConfig:
    top = {
        key: settings.pop(key)
        for key in list(settings)
        if key in TrainingConfig.__dataclass_fields__
    }
    return config_for(folder, stage, views, MODEL, production=ProductionConfig(**settings), **top)


def test_production_settings_are_checked() -> None:
    settings = ProductionConfig(precision="auto", gradient_accumulation=2)
    assert ProductionConfig.from_dict(settings.to_dict()) == settings
    for wrong in (
        {"precision": "fp8"},
        {"gradientAccumulation": 0},
        {"unknown": 1},
        {"timeBudgetSeconds": 10, "stopMarginSeconds": 10},
        {"remoteBackupBackend": "kaggle", "remoteBackupTarget": "name"},
        {"remoteBackupBackend": "filesystem"},
        {"lengthBucketing": "yes"},
    ):
        with pytest.raises(ContractError):
            ProductionConfig.from_dict(wrong)


def test_validation_cache_is_reused_and_bound_to_content(tmp_path, views, monkeypatch) -> None:
    data = tmp_path / "data"
    shutil.copytree(views, data)
    cache = tmp_path / "cache"
    with ShardReader() as reader:
        first = ViewIndex(data, reader, cache_dir=cache)
        assert not first.cached
        with monkeypatch.context() as patch:
            patch.setattr(ViewIndex, "_scan", lambda *_args: pytest.fail("scanned again"))
            moved = tmp_path / "moved"
            shutil.copytree(data, moved)
            again = ViewIndex(moved, reader, cache_dir=cache)
        assert again.cached and again.fingerprint == first.fingerprint
        for name in ("game_of", "deal_of", "splits", "objectives", "shard_of", "row_of"):
            assert np.array_equal(getattr(first, name), getattr(again, name))
        assert again.game_names == first.game_names
        records = StreamedRecords(again, reader, "train", "ownership")
        assert sum(map(len, records.batches(8))) == len(records)

        next(cache.glob("*.npz")).write_bytes(b"damaged")
        assert not ViewIndex(data, reader, cache_dir=cache).cached
        with monkeypatch.context() as patch:
            patch.setattr(validation_cache, "validator_identity", lambda: "other")
            assert not ViewIndex(data, reader, cache_dir=cache).cached
        with pytest.raises(ContractError, match="outside"):
            ViewIndex(data, reader, cache_dir=data / "cache")
        shard = next(data.rglob("*.jsonl"))
        shard.write_bytes(shard.read_bytes() + b"{}\n")
        with pytest.raises(ContractError):
            ViewIndex(data, reader, cache_dir=cache)


def test_game_subsets_keep_whole_games(views) -> None:
    with ShardReader() as reader:
        index = ViewIndex(views, reader)
        records = StreamedRecords(index, reader, "train", "ownership")
        subset = records.limited(9, 1, "games")
        assert 0 < len(subset) <= 9
        assert np.array_equal(subset.positions, records.limited(9, 1, "games").positions)
        for game in subset.game_ids():
            code = index.game_names.index(game)
            whole = (index.game_of[records.positions] == code).sum()
            assert (index.game_of[subset.positions] == code).sum() == whole


def test_batched_imitation_matches_single_scoring() -> None:
    rows = make_rows("p", 2, per_game=4)
    rows[1]["input"]["history"] = []
    rows[1]["input"]["privateHistory"] = []
    encoded = [encode_view(parse_training_view(row), demonstration=True) for row in rows]
    policy = small_policy()
    policy.set_eval_mode()
    cpu = torch.device("cpu")
    batch = collate_demonstrations(encoded, cpu)
    assert "true_owners" not in batch
    with torch.no_grad():
        logits = imitation.score_imitation_batch(policy, batch)
        losses, measured = imitation.imitation_losses(
            logits, batch["candidate_mask"], batch["selected"]
        )
        for row, view in enumerate(encoded):
            single = imitation.score_encoded_demonstration(policy, view, cpu)
            count = single.logits.shape[0]
            torch.testing.assert_close(logits[row, :count], single.logits, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(
                losses[row], imitation.behavior_cloning_loss(single), atol=1e-4, rtol=1e-4
            )
    assert measured["legal"].all() and float(measured["illegal"]) <= 1e-6


def test_micro_batches_respect_the_event_budget(views) -> None:
    with ShardReader() as reader:
        records = StreamedRecords(ViewIndex(views, reader), reader, "train", "ownership")
        group = next(records.batches(16))
    settings = ProductionConfig(max_batch_events=400, length_bucketing=True)
    parts = session.micro_batches(group, 8, settings)
    assert sorted(map(id, (item for part in parts for item in part))) == sorted(map(id, group))
    for part in parts:
        width = max(map(session.history_length, part)) + session.FIXED_TOKENS
        assert len(part) <= 8 and (len(part) == 1 or len(part) * width <= 400)


def test_precision_and_schedule() -> None:
    cpu = torch.device("cpu")
    assert resolve_precision("auto", cpu) == "fp32"
    with pytest.raises(ContractError, match="CUDA"):
        resolve_precision("fp16", cpu)
    assert learning_rate_factor("cosine", 0, 4, 100, 0.1) == 0.25
    assert learning_rate_factor("cosine", 4, 4, 100, 0.1) == pytest.approx(1.0)
    assert learning_rate_factor("linear", 100, 4, 100, 0.1) == pytest.approx(0.1)


@pytest.mark.parametrize("stage", ["supervised", "imitation"])
def test_a_budget_stop_resumes_exactly(tmp_path, views, stage) -> None:
    settings = {
        "gradient_accumulation": 2,
        "length_bucketing": True,
        "max_batch_events": 600,
        "lr_schedule": "cosine",
        "warmup_steps": 2,
        "validate_imitation": stage == "imitation",
        "detailed_metrics": True,
        "recovery_checkpoints": 2,
    }
    whole, parts = tmp_path / "whole", tmp_path / "parts"
    RUN[stage](production_config(whole, stage, views, **settings))
    stopped = RUN[stage](production_config(parts, stage, views, max_optimizer_steps=2, **settings))
    assert stopped["stop_reason"] == "step_budget" and stopped["minibatch"] == 2
    assert read_summary(parts / "logs")["status"] == "step_budget"
    folder = parts / "checkpoints"
    assert len(recovery_checkpoints(folder, stage)) == 1
    resumed = runner.resume(
        str(folder), overrides={"production.maxOptimizerSteps": None}, stage=stage
    )
    assert resumed["epoch"] == 3 and "status" not in resumed
    assert len(recovery_checkpoints(folder, stage)) == 2
    for name in (stage, f"{stage}-latest"):
        assert_same(final_state(whole, name), final_state(parts, name), name)
    train = next(row for row in read_rows(whole / "logs") if row["event"] == "train")
    assert "data/padding_overhead" in train["metrics"]
    with pytest.raises(ContractError, match="production.gradientAccumulation"):
        runner.resume(
            str(folder / f"{stage}-latest.pt"), overrides={"production.gradientAccumulation": 1}
        )


def test_imitation_validates_each_epoch_and_stops_early(tmp_path, views, monkeypatch) -> None:
    scores = iter([1.0, 2.0, 3.0, 4.0])
    original = imitation.evaluate_behavior_cloning

    def worse(*args):
        return {**original(*args), "nll": next(scores)}

    monkeypatch.setattr(imitation, "evaluate_behavior_cloning", worse)
    config = production_config(
        tmp_path,
        "imitation",
        views,
        validate_imitation=True,
        supervised_epochs=4,
        early_stopping_patience=1,
    )
    result = runner.run_imitation(config)
    assert result["epoch"] == 2 and result["nll"] == 1.0
    best = load_training_checkpoint(tmp_path / "checkpoints" / "imitation.pt")
    latest = load_training_checkpoint(tmp_path / "checkpoints" / "imitation-latest.pt")
    key = next(iter(best["actor"]))
    assert torch.equal(best["extras"]["latestState"]["actor"][key], latest["actor"][key])
    assert not torch.equal(best["actor"][key], latest["actor"][key])
    assert runner.resume(str(tmp_path / "checkpoints" / "imitation.pt"))["epoch"] == 2


def test_time_and_memory_budgets(tmp_path, views, monkeypatch) -> None:
    monkeypatch.setattr(session, "process_memory_mb", lambda: 10_000.0)
    config = production_config(tmp_path / "memory", "supervised", views, memory_limit_mb=100)
    assert runner.run_supervised(config)["stop_reason"] == "memory_budget"
    config = production_config(tmp_path / "time", "supervised", views, time_budget_seconds=1e-6)
    assert runner.run_supervised(config)["stop_reason"] == "time_budget"


def test_an_interruption_saves_an_emergency_checkpoint(tmp_path, views, monkeypatch) -> None:
    original = session.TrainingSession.checkpoint_due
    calls = []

    def interrupt(self, step):
        calls.append(step)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return original(self, step)

    monkeypatch.setattr(session.TrainingSession, "checkpoint_due", interrupt)
    config = production_config(tmp_path, "supervised", views, emergency_checkpoint=True)
    with pytest.raises(KeyboardInterrupt):
        runner.run_supervised(config)
    saved = load_training_checkpoint(tmp_path / "checkpoints" / "supervised-latest.pt")
    assert saved["extras"]["minibatch"] == 2


def test_backups_and_bundles(tmp_path, views, monkeypatch) -> None:
    store = tmp_path / "store"
    config = production_config(
        tmp_path / "run",
        "supervised",
        views,
        supervised_epochs=1,
        remote_backup_backend="filesystem",
        remote_backup_target=str(store),
    )
    runner.run_supervised(config)
    bundles = discover_bundles(store)
    assert bundles
    restored = restore_bundle(bundles[0], tmp_path / "restored")
    assert restored.name == "supervised-latest.pt"
    assert (tmp_path / "restored" / "supervised.pt").exists()

    class Broken:
        calls = 0

        def publish(self, bundle, name):
            Broken.calls += 1
            raise OSError("offline")

    backup = RemoteBackup({"retries": 2, "retrySeconds": 0}, store=Broken())
    assert backup.offer(restored, 1)
    backup.close()
    assert Broken.calls == 3 and backup.failures == 1
    for name in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
        monkeypatch.delenv(name, raising=False)
    kaggle = RemoteBackup({"kind": "kaggle", "destination": "owner/name"})
    assert kaggle.unavailable and not kaggle.offer(restored, 1)
    kaggle.close()
    bundle = create_bundle([restored], tmp_path / "b", {})
    FilesystemStore(tmp_path / "s").publish(bundle, "one")
    with pytest.raises(ContractError, match="already exists"):
        FilesystemStore(tmp_path / "s").publish(bundle, "one")
    (bundle / restored.name).write_bytes(b"changed")
    with pytest.raises(ContractError, match="SHA-256"):
        verify_bundle(bundle)


def test_heldout_evaluation(tmp_path, views) -> None:
    runner.run_supervised(production_config(tmp_path, "supervised", views, supervised_epochs=1))
    checkpoint = tmp_path / "checkpoints" / "supervised.pt"
    with pytest.raises(ContractError, match="locked"):
        evaluate_heldout(checkpoint, views)
    report = evaluate_heldout(checkpoint, views, confirm_final_test=True, batch_size=4)
    assert report["split"] == "test" and report["records"] > 0
    assert np.isfinite(report["metrics"]["nll"])
    action = evaluate_heldout(checkpoint, views, split="validation", objective="imitation")
    assert action["metrics"]["legal_action_compliance"] == 1.0


def test_a_cuda_config_runs_on_cpu_with_an_override(tmp_path, views, capsys) -> None:
    config = replace(production_config(tmp_path, "supervised", views), device="cuda")
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config.to_dict()), encoding="utf-8")
    arguments = ["--stage", "supervised", "--config", str(path), "--device", "cpu"]
    assert runner.main([*arguments, "--set", "production.maxOptimizerSteps=1"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "step_budget"


def test_self_play_recovery_and_relocation(tmp_path) -> None:
    config = TrainingConfig(
        stage="self_play",
        seed=4,
        max_decisions=4,
        max_updates=2,
        max_games=2,
        max_transitions_per_game=8,
        ppo_epochs=1,
        batch_size=2,
        wall_clock_seconds=90,
        checkpoint_dir=str(tmp_path / "self"),
        log_dir=str(tmp_path / "logs"),
        checkpoint_every_steps=1,
        model_config_path=MODEL,
        production=ProductionConfig(recovery_checkpoints=2),
    )
    runner.run_self_play(config)
    folder = Path(config.checkpoint_dir)
    assert len(recovery_checkpoints(folder, "self_play")) == 2
    snapshot = next(folder.glob("*.snapshot.pt"), None)
    if snapshot is not None:
        with pytest.raises(ContractError, match="snapshot"):
            runner.resume(str(snapshot))
    moved = tmp_path / "moved"
    shutil.move(folder, moved)
    assert latest_recovery_checkpoint(moved, "self_play").parent == moved
    resumed = runner.resume(
        str(moved), overrides={"checkpointDir": str(moved), "maxUpdates": 1}, stage="self_play"
    )
    assert resumed["updates"] == 1
