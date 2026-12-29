from __future__ import annotations

import getpass
import json
import math
import os
import re
import shutil
import socket
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from literature_ai.contracts.errors import ContractError
from literature_ai.training import runner, supervised
from literature_ai.training.checkpoints import load_training_checkpoint
from literature_ai.training.config import TrainingConfig
from literature_ai.training.evaluation_runner import main as evaluation_main
from literature_ai.training.metrics import ExperimentLogger
from literature_ai.training.observability import (
    ObservabilityConfig,
    dataset_fingerprint,
    is_uploaded_metric,
    training_metadata,
    uploaded_metadata,
)
from literature_ai.training.population import OpponentSpec
from literature_ai.training.profiling import StepObserver, SystemMonitor
from literature_ai.training.rollout_buffer import RolloutBuffer
from literature_ai.training.runner import _SelfPlayTally, run_imitation, run_mappo, run_supervised
from literature_ai.training.supervised import history_bucket
from literature_ai.training.tracking import PRIVACY_SETTINGS
from tests.training.observability_helpers import (
    FakeWandb,
    read_rows,
    read_summary,
    run_folder,
    supervised_config,
    write_views,
)
from tests.training.view_helpers import make_training_view
from tests.training.view_io import write_view_dir

SECRET = "f" * 40
CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def no_credentials_or_network(monkeypatch, tmp_path) -> None:
    for name in ("WANDB_API_KEY", "WANDB_MODE", "WANDB_PROJECT", "WANDB_ENTITY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setenv("NETRC", str(tmp_path / "no-netrc"))
    connect = socket.socket.connect

    def local_only(self, address):
        if isinstance(address, tuple) and address[0] not in {"127.0.0.1", "::1", "localhost"}:
            raise AssertionError(f"test tried to reach {address}")
        return connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", local_only)


@pytest.fixture
def fake(monkeypatch) -> FakeWandb:
    module = FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", module)
    monkeypatch.setenv("WANDB_API_KEY", SECRET)
    return module


def logger_for(tmp_path: Path, mode: str = "disabled", **options) -> ExperimentLogger:
    return ExperimentLogger(
        tmp_path / "logs",
        {"stage": "supervised"},
        observability=ObservabilityConfig(wandb_mode=mode, system_every_seconds=0, **options),
    )


def weights(path: Path) -> dict[str, torch.Tensor]:
    payload = load_training_checkpoint(path)
    return {
        f"{part}.{name}": value
        for part in ("transformer", "actor", "critic")
        for name, value in payload[part].items()
    }


# Configuration


def test_existing_configs_load_with_wandb_disabled() -> None:
    for path in sorted(Path("configs/training").glob("*.json")):
        settings = json.loads(path.read_text(encoding="utf-8"))
        if settings.get("initializationMode") == "stage_init":
            settings["initCheckpoint"] = "previous.pt"
        if settings.get("device") == "cuda" and not torch.cuda.is_available():
            settings["device"] = "cpu"
        config = TrainingConfig.from_dict(settings)
        assert config.observability.wandb_mode == "disabled", path
        assert TrainingConfig.from_dict(config.to_dict()) == config


@pytest.mark.parametrize(
    "settings",
    [
        {"wandbMode": "on"},
        {"resume": "maybe"},
        {"logEverySteps": 0},
        {"systemEverySeconds": -1},
        {"systemEverySeconds": float("nan")},
        {"initTimeoutSeconds": 0},
        {"project": "../elsewhere"},
        {"runName": "C:\\Users\\someone"},
        {"entity": "https://example.com"},
        {"apiKey": "anything"},
    ],
)
def test_invalid_settings_are_rejected(settings) -> None:
    with pytest.raises(ContractError):
        TrainingConfig.from_dict({"observability": settings})


def test_a_key_in_the_config_is_rejected_without_being_repeated() -> None:
    with pytest.raises(ContractError) as caught:
        ObservabilityConfig.from_dict({"project": SECRET})
    assert SECRET not in str(caught.value)


# Local logging


def test_disabled_mode_never_loads_wandb(tmp_path, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "wandb", None)
    run_supervised(supervised_config(tmp_path))
    summary = read_summary(tmp_path / "logs")
    assert (summary["status"], summary["wandb_mode"]) == ("finished", "disabled")


def test_supervised_rows_have_consistent_counters_and_times(tmp_path) -> None:
    result = run_supervised(supervised_config(tmp_path))
    rows = read_rows(tmp_path / "logs")
    steps = [(row["event"], row["global_step"], row["epoch"]) for row in rows]
    # Five records in batches of two make three steps an epoch: a full interval
    # of two, then the rest at the end of the epoch.
    assert [item for item in steps if item[0] != "system"] == [
        ("train", 2, 0),
        ("train", 3, 0),
        ("epoch", 3, 0),
        # Every epoch saves a checkpoint to resume from, and the best one when it improved.
        ("checkpoint", 3, 1),
        ("checkpoint", 3, 1),
        ("train", 5, 1),
        ("train", 6, 1),
        ("epoch", 6, 1),
        ("checkpoint", 6, 2),
        ("checkpoint", 6, 2),
    ]
    seconds = [row["wall_clock_seconds"] for row in rows]
    assert seconds == sorted(seconds)
    assert seconds[-1] > seconds[0]
    epochs = [row for row in rows if row["event"] == "epoch"]
    assert [row["nll"] for row in epochs] == [row["nll"] for row in result["history"]]
    assert epochs[0]["train_loss"] == epochs[0]["metrics"]["train/epoch_loss"]
    assert epochs[0]["metrics"]["ownership/by_difficulty/100/examples"] == 2
    kinds = [row["kind"] for row in rows if row["event"] == "checkpoint"]
    assert kinds == ["latest:supervised-latest.pt", "best:supervised.pt"] * 2


def test_rows_are_on_disk_while_training_runs(tmp_path, monkeypatch) -> None:
    seen = []
    evaluate = supervised.evaluate_supervised

    def spy(*args):
        seen.append([row["event"] for row in read_rows(tmp_path / "logs")])
        return evaluate(*args)

    monkeypatch.setattr(supervised, "evaluate_supervised", spy)
    run_supervised(supervised_config(tmp_path))
    assert seen[0].count("train") == 2 and "epoch" not in seen[0]
    assert seen[1].count("train") == 4 and seen[1].count("epoch") == 1


def test_runs_do_not_share_files(tmp_path) -> None:
    first = logger_for(tmp_path)
    second = logger_for(tmp_path)
    first.log({"value": 1})
    second.log({"value": 2})
    assert first.log_dir != second.log_dir
    for logger, value in ((first, 1), (second, 2)):
        lines = logger.metrics_path.read_text(encoding="utf-8").splitlines()
        assert [json.loads(line)["value"] for line in lines] == [value]


def test_values_are_strict_json(tmp_path) -> None:
    logger = logger_for(tmp_path)
    logger.emit(
        "train",
        {
            "train/loss": float("nan"),
            "train/grad_norm": torch.tensor(float("inf")),
            "train/learning_rate": np.float32(0.5),
            "validation/records": np.int64(3),
        },
        step=1,
    )
    row = read_rows(tmp_path / "logs")[0]
    assert row["metrics"] == {
        "train/loss": None,
        "train/grad_norm": None,
        "train/learning_rate": 0.5,
        "validation/records": 3,
    }
    assert row["nonfinite"] == ["metrics.train/loss", "metrics.train/grad_norm"]


def test_the_same_step_is_logged_once(tmp_path) -> None:
    logger = logger_for(tmp_path)
    assert logger.emit("train", {"train/loss": 1.0}, step=4, epoch=0)
    assert not logger.emit("train", {"train/loss": 1.0}, step=4, epoch=0)
    assert logger.emit("epoch", {"validation/loss": 1.0}, step=4, epoch=0)
    assert len(read_rows(tmp_path / "logs")) == 2


def test_rows_wait_for_a_locked_file(tmp_path, monkeypatch, caplog) -> None:
    logger = logger_for(tmp_path)
    opened = Path.open

    def locked(self, *args, **options):
        if self == logger.metrics_path:
            raise PermissionError("locked")
        return opened(self, *args, **options)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", locked)
        logger.emit("train", {"train/loss": 1.0}, step=1)
    logger.emit("train", {"train/loss": 2.0}, step=2)
    assert [row["global_step"] for row in read_rows(tmp_path / "logs")] == [1, 2]
    assert "Could not write" in caplog.text


# Endings and resuming


@pytest.mark.parametrize(
    ("error", "status"),
    [(KeyboardInterrupt(), "interrupted"), (RuntimeError(f"broken {SECRET}"), "failed")],
)
def test_an_ended_run_keeps_its_rows_and_closes(tmp_path, monkeypatch, fake, error, status) -> None:
    evaluate = supervised.evaluate_supervised
    calls = []

    def stop_second(*args):
        calls.append(1)
        if len(calls) == 2:
            raise error
        return evaluate(*args)

    monkeypatch.setattr(supervised, "evaluate_supervised", stop_second)
    with pytest.raises(type(error)):
        run_supervised(supervised_config(tmp_path, "online"))
    events = [row["event"] for row in read_rows(tmp_path / "logs")]
    assert events.count("train") == 4 and events.count("epoch") == 1
    summary = read_summary(tmp_path / "logs")
    assert summary["status"] == status
    assert SECRET not in json.dumps(summary)
    assert fake.runs[0].exit_code == 1
    assert fake.runs[0].summary["run_status"] == status
    assert "broken" not in json.dumps(fake.runs[0].summary)


def resumed(config: TrainingConfig, tmp_path: Path, epochs: int, behavior: str) -> TrainingConfig:
    return replace(
        config,
        supervised_epochs=epochs,
        initialization_mode="resume",
        resume_checkpoint=str(tmp_path / "checkpoints" / "supervised-latest.pt"),
        observability=replace(config.observability, resume=behavior),
    )


def test_resume_starts_a_linked_run_by_default(tmp_path, fake) -> None:
    config = supervised_config(tmp_path, "online")
    run_supervised(config)
    first = run_folder(tmp_path / "logs")
    run_supervised(resumed(config, tmp_path, 3, "new"))
    assert run_folder(tmp_path / "logs") != first
    epochs = [row for row in read_rows(tmp_path / "logs") if row["event"] == "epoch"]
    assert [(row["epoch"], row["global_step"]) for row in epochs] == [(2, 9)]
    uploaded = fake.runs[1].options
    assert uploaded["config"]["resume.parentRunId"] == first.name
    assert uploaded["config"]["resume.checkpoint"] == "supervised-latest.pt"
    assert uploaded["resume"] is None


def test_continue_extends_the_run_without_duplicates(tmp_path, fake) -> None:
    config = supervised_config(tmp_path, "online")
    run_supervised(config)
    folder = run_folder(tmp_path / "logs")
    with (folder / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        handle.write('{"cut off')  # As left by a killed process.
    logger = ExperimentLogger(
        tmp_path / "logs",
        config.to_dict(),
        observability=replace(config.observability, resume="continue"),
        parent_run_id=folder.name,
    )
    assert not logger.emit("epoch", {"validation/loss": 1.0}, step=6, epoch=1)
    assert logger.emit("epoch", {"validation/loss": 1.0}, step=9, epoch=2)
    logger.close()
    rows = []
    for line in (folder / "metrics.jsonl").read_text(encoding="utf-8").splitlines():
        if line != '{"cut off':
            rows.append(json.loads(line))
    keys = [
        (row["event"], row["global_step"], row["epoch"], row.get("kind"))
        for row in rows
        if row["event"] not in {"system", "resumed"}
    ]
    assert len(keys) == len(set(keys))
    seconds = [row["wall_clock_seconds"] for row in rows]
    assert seconds == sorted(seconds)
    assert fake.runs[1].options["id"] == folder.name
    assert fake.runs[1].options["resume"] == "allow"


# W&B


def test_online_run_is_private_and_uses_our_steps(tmp_path, fake) -> None:
    run_supervised(supervised_config(tmp_path, "online"))
    run = fake.runs[0]
    assert run.options["mode"] == "online"
    assert PRIVACY_SETTINGS.items() <= run.options["settings"].items()
    assert ("*", {"step_metric": "global_step"}) in run.defined
    assert run.exit_code == 0
    steps = [row["global_step"] for row in run.rows]
    assert steps == sorted(steps)
    names = {name for row in run.rows for name in row} - {"global_step", "epoch"}
    assert all(is_uploaded_metric(name) for name in names)
    assert {"train/loss", "validation/loss", "ownership/ece", "checkpoints/size_mb"} <= names
    assert run.summary["checkpoints/best_file"] == "supervised.pt"
    assert read_summary(tmp_path / "logs")["not_uploaded"] == []


def test_nothing_private_is_uploaded(tmp_path, fake) -> None:
    config = supervised_config(tmp_path, "online", experiment_id=str(tmp_path))
    run_supervised(config)
    run = fake.runs[0]
    options = {key: value for key, value in run.options.items() if key != "dir"}
    sent = json.dumps([options, run.rows, run.summary])
    forbidden = [
        SECRET,
        str(tmp_path),
        json.dumps(str(tmp_path))[1:-1],
        "views.jsonl",
        "g-train",
        "g-val",
        "deal-",
        "heuristic-balanced",
        '"owners"',
        "ownHand",
        socket.gethostname(),
    ]
    assert [text for text in forbidden if text in sent] == []


def test_unlisted_and_nonfinite_metrics_stay_local(tmp_path, fake) -> None:
    logger = logger_for(tmp_path, "online")
    logger.emit(
        "train",
        {"train/loss": float("nan"), "ownership/true_owners": 3, "train/grad_norm": 1.0},
        step=1,
        record={"hands": [1, 2, 3]},
    )
    logger.close()
    assert fake.runs[0].rows == [{"train/grad_norm": 1.0, "global_step": 1}]
    assert read_summary(tmp_path / "logs")["not_uploaded"] == ["ownership/true_owners"]


def test_seed_is_uploaded_only_where_it_does_not_deal_cards() -> None:
    for stage, expected in (("supervised", 7), ("imitation", 7), ("mappo", None)):
        metadata = uploaded_metadata(training_metadata({"stage": stage, "seed": 7}, {}))
        assert metadata.get("trainingSeed") == expected
        assert "seed" not in metadata


def test_metadata_drops_paths_and_unknown_fields(monkeypatch) -> None:
    monkeypatch.setenv("WANDB_API_KEY", SECRET)
    unsafe = {
        "rewardConfig": "C:\\private\\r1",
        "optimizer": "/home/someone/adam",
        "experimentId": f"run-{SECRET}",
        "datasetPath": "views",
        "learningRate": float("inf"),
        "difficulty": {"A1": 5},
    }
    assert uploaded_metadata({**unsafe, "batchSize": 4}) == {"batchSize": 4}


def test_missing_credentials_fall_back_to_offline(tmp_path, fake, monkeypatch, caplog) -> None:
    monkeypatch.delenv("WANDB_API_KEY")
    logger_for(tmp_path, "online").close()
    assert fake.attempts == ["offline"]
    assert "No W&B credentials" in caplog.text


def test_a_netrc_login_counts_as_credentials(tmp_path, fake, monkeypatch) -> None:
    monkeypatch.delenv("WANDB_API_KEY")
    login = tmp_path / "netrc"
    login.write_text(f"machine api.wandb.ai\n  login user\n  password {SECRET}\n")
    monkeypatch.setenv("NETRC", str(login))
    logger_for(tmp_path, "online").close()
    assert fake.attempts == ["online"]


def test_start_failures_never_stop_training(tmp_path, monkeypatch, caplog) -> None:
    module = FakeWandb({"online": ConnectionError(f"no route, key {SECRET}")})
    monkeypatch.setitem(sys.modules, "wandb", module)
    monkeypatch.setenv("WANDB_API_KEY", SECRET)
    logger_for(tmp_path, "online").close()
    assert module.attempts == ["online", "offline"]
    module.init_errors["offline"] = OSError("disk")
    run_supervised(supervised_config(tmp_path, "online"))
    assert read_summary(tmp_path / "logs")["wandb_mode"] == "disabled"
    assert "no route" in caplog.text and SECRET not in caplog.text


def test_missing_package_is_reported_once(tmp_path, monkeypatch, caplog) -> None:
    monkeypatch.setitem(sys.modules, "wandb", None)
    run_supervised(supervised_config(tmp_path, "offline"))
    assert caplog.text.count("uv sync --extra tracking") == 1


def test_an_old_wandb_that_cannot_be_made_private_is_refused(tmp_path, fake, caplog) -> None:
    class OldSettings:
        model_fields = {"save_code": None}

    fake.Settings = OldSettings
    logger_for(tmp_path, "offline").close()
    assert fake.runs == [] and "upgrade wandb" in caplog.text


def test_network_failure_during_training_leaves_local_rows(tmp_path, fake, caplog) -> None:
    fake.log_error = ConnectionError("connection lost")
    run_supervised(supervised_config(tmp_path, "online"))
    summary = read_summary(tmp_path / "logs")
    assert summary["status"] == "finished"
    assert "connection lost" in summary["wandb_error"]
    assert caplog.text.count("W&B logging failed") == 1
    assert sum(row["event"] == "epoch" for row in read_rows(tmp_path / "logs")) == 2


def test_real_offline_run_holds_nothing_private(tmp_path, monkeypatch) -> None:
    pytest.importorskip("wandb")
    config = supervised_config(tmp_path, "offline")
    run_supervised(config)
    folder = run_folder(tmp_path / "logs")
    assert read_summary(tmp_path / "logs")["wandb_mode"] == "offline"
    recorded = list(folder.rglob("run-*.wandb"))
    assert len(recorded) == 1
    content = recorded[0].read_bytes().lower()
    assert b"validation/loss" in content
    private = [getpass.getuser(), socket.gethostname(), "views.jsonl", "g-train", "deal-train"]
    assert [text for text in private if text.lower().encode() in content] == []
    # Other than W&B's own debug logs, which are never synced, nothing else is stored.
    others = [path for path in recorded[0].parent.rglob("*") if path.is_file()]
    assert {path.suffix for path in others} <= {".wandb", ".log"}


@pytest.mark.parametrize("mode", ["disabled", "offline"])
def test_logging_does_not_change_the_trained_weights(tmp_path, monkeypatch, mode) -> None:
    if mode == "offline":
        pytest.importorskip("wandb")
    logged = supervised_config(tmp_path, mode)
    run_supervised(logged)
    train = supervised.train_supervised

    def without_logger(*args, logger, **options):
        return train(*args, **options)

    monkeypatch.setattr(runner, "train_supervised", without_logger)
    run_supervised(
        replace(logged, checkpoint_dir=str(tmp_path / "plain"), log_dir=str(tmp_path / "plain-l"))
    )
    left = weights(tmp_path / "checkpoints" / "supervised.pt")
    right = weights(tmp_path / "plain" / "supervised.pt")
    assert left.keys() == right.keys()
    assert all(torch.equal(left[name], right[name]) for name in left)


# Other stages


def test_imitation_metrics(tmp_path, fake) -> None:
    demonstrations = write_views(tmp_path / "demo.jsonl", train=3, validation=0)
    validation = write_views(tmp_path / "check.jsonl", train=0, validation=2)
    run_imitation(
        TrainingConfig(
            stage="imitation",
            demonstration_path=str(demonstrations),
            validation_demonstration_path=str(validation),
            supervised_epochs=2,
            batch_size=2,
            checkpoint_dir=str(tmp_path / "imitation"),
            log_dir=str(tmp_path / "logs"),
            observability=ObservabilityConfig(wandb_mode="online"),
        )
    )
    rows = read_rows(tmp_path / "logs")
    events = [(row["event"], row["global_step"]) for row in rows if row["event"] != "system"]
    assert events == [
        ("train", 2),
        ("epoch", 2),
        ("checkpoint", 2),
        ("train", 4),
        ("epoch", 4),
        ("checkpoint", 4),
        ("validation", 4),
        ("checkpoint", 4),
    ]
    metrics = next(row["metrics"] for row in rows if row["event"] == "validation")
    assert metrics["imitation/by_action/REQUEST_CARD/count"] == 2
    assert metrics["imitation/action_accuracy"] in (0.0, 1.0)
    # The fixture offers two legal actions.
    assert 0.0 < metrics["imitation/policy_entropy"] <= math.log(2) + 1e-6
    settings = fake.runs[0].options["config"]
    assert (settings["imitationRecordsSeen"], settings["imitationRecordsEligible"]) == (3, 3)


@pytest.mark.parametrize("stage", ["mappo", "self_play", "joint_finetuning"])
def test_reinforcement_learning_metrics(tmp_path, fake, stage) -> None:
    config = TrainingConfig(
        stage=stage,
        max_decisions=3,
        max_transitions_per_game=6,
        max_updates=2,
        max_games=2,
        ppo_epochs=2,
        freeze_belief_encoder=stage != "joint_finetuning",
        joint_encoder_training=stage == "joint_finetuning",
        checkpoint_dir=str(tmp_path / "checkpoints"),
        log_dir=str(tmp_path / "logs"),
        observability=ObservabilityConfig(wandb_mode="online"),
    )
    if stage == "self_play":
        runner.run_self_play(config)
    elif stage == "joint_finetuning":
        runner.run_joint_finetuning(config)
    else:
        run_mappo(config)
    updates = [row for row in read_rows(tmp_path / "logs") if row["event"] == "update"]
    assert [row["update"] for row in updates] == [0, 1]
    assert "policy_loss" in updates[0]  # The older flat fields are still there.
    steps = [row["global_step"] for row in updates]
    assert 0 < steps[0] < steps[1]
    metrics = updates[-1]["metrics"]
    for name in ("actor_loss", "critic_loss", "approx_kl", "clip_fraction", "explained_variance"):
        assert f"mappo/{name}" in metrics
    assert metrics["mappo/completed_games"] + metrics["mappo/truncated_games"] == 2
    if stage == "self_play":
        opponents = [value for name, value in metrics.items() if "/opponents_" in name]
        assert sum(opponents) == 12
        # These games are cut off, so there is no win rate to report.
        assert "self_play/win_rate" not in metrics
    assert read_summary(tmp_path / "logs")["not_uploaded"] == []
    assert "trainingSeed" not in fake.runs[0].options["config"]
    assert '"seed"' not in json.dumps(fake.runs[0].options["config"])


def test_win_rate_counts_only_games_that_measure_strength() -> None:
    def game(winner: str | None) -> RolloutBuffer:
        buffer = RolloutBuffer("test")
        buffer.terminated, buffer.truncated = winner is not None, winner is None
        buffer.winning_team_id = winner
        return buffer

    ours, theirs = OpponentSpec("current", "current"), OpponentSpec("random", "random")
    one_side = {"A1": ours, "A2": ours, "A3": theirs, "B1": theirs, "B2": theirs, "B3": theirs}
    both_sides = {**one_side, "B1": ours}
    tally = _SelfPlayTally()
    for winner, assignment in (
        ("A", one_side),
        ("B", one_side),
        ("A", both_sides),
        (None, one_side),
    ):
        tally.add(game(winner), assignment)
    assert (tally.completed, tally.truncated, tally.decided, tally.wins) == (3, 1, 2, 1)


def test_evaluation_logs_its_summary(tmp_path, fake) -> None:
    output = tmp_path / "evaluation"
    assert evaluation_main(["--output", str(output), "--wandb", "online"]) == 0
    summary = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))["summary"]
    metrics = next(
        row["metrics"] for row in read_rows(output / "logs") if row["event"] == "evaluation"
    )
    assert metrics["evaluation/matches"] == summary["matches"]
    assert ("evaluation/win_rate" in metrics) == (summary["evaluated_win_rate"] is not None)
    assert "seed" not in json.dumps(fake.runs[0].options["config"])


# Measurements


def test_step_rows_average_and_count_nonfinite_values(tmp_path) -> None:
    logger = logger_for(tmp_path, log_every_steps=3)
    observer = StepObserver(logger, CPU, total_steps=6)
    for loss, norm in ((1.0, 2.0), (float("nan"), float("inf")), (3.0, 4.0)):
        observer.end_step({"train/loss": loss, "train/grad_norm": torch.tensor(norm)}, samples=2)
    observer.flush()
    rows = read_rows(tmp_path / "logs")
    assert len(rows) == 1
    metrics = rows[0]["metrics"]
    assert (metrics["train/loss"], metrics["train/grad_norm"]) == (2.0, 3.0)
    assert (metrics["train/nonfinite_losses"], metrics["train/nonfinite_gradients"]) == (1, 1)
    assert metrics["performance/eta_seconds"] > 0


def test_system_samples_follow_the_interval_and_work_without_a_gpu(monkeypatch) -> None:
    clock = [100.0]
    monkeypatch.setattr(time, "perf_counter", lambda: clock[0])
    monitor = SystemMonitor(10.0, CPU)
    first = monitor.sample()
    assert not any("gpu" in name for name in first)
    clock[0] += 9.0
    assert monitor.sample() == {}
    clock[0] += 1.0
    assert set(monitor.sample()) == set(first)
    assert SystemMonitor(0, CPU).sample(force=True) == {}
    monkeypatch.setitem(sys.modules, "psutil", None)
    assert SystemMonitor(10.0, CPU).sample() == {}


def test_command_line_smoke_run(tmp_path, monkeypatch, fake, capsys) -> None:
    settings = json.loads(Path("configs/training/observability_smoke.json").read_text())
    write_views(tmp_path / "views.jsonl")
    settings["datasetPath"] = str(tmp_path / "views.jsonl")
    settings["checkpointDir"] = settings["logDir"] = str(tmp_path / "run")
    config = tmp_path / "config.json"
    config.write_text(json.dumps(settings))
    arguments = ["--stage", "supervised", "--config", str(config), "--device", "cpu"]
    assert runner.main([*arguments, "--wandb", "online", "--run-name", "my smoke"]) == 0
    assert "best_validation_nll" in json.loads(capsys.readouterr().out)
    assert fake.runs[0].options["name"] == "my smoke"
    assert runner.main(["--resume", str(tmp_path / "run" / "supervised-latest.pt")]) == 0
    assert (
        runner.main(
            ["--resume", str(tmp_path / "run" / "supervised-latest.pt"), "--wandb", "disabled"]
        )
        == 0
    )
    assert [run.options["name"] for run in fake.runs] == ["my smoke", "my smoke"]


def test_history_buckets() -> None:
    assert [history_bucket(length) for length in (0, 31, 32, 255, 256, 491)] == [
        "000-031",
        "000-031",
        "032-063",
        "128-255",
        "256-up",
        "256-up",
    ]


def test_step_overhead_is_small(tmp_path) -> None:
    logger = logger_for(tmp_path, log_every_steps=50)
    observer = StepObserver(logger, CPU)
    norm = torch.tensor(1.0)
    started = time.perf_counter()
    for _ in range(1000):
        for name in ("data", "forward", "loss", "backward", "optimizer"):
            with observer.phase(name):
                pass
        observer.end_step({"train/loss": 1.0, "train/grad_norm": norm}, samples=1)
    seconds = (time.perf_counter() - started) / 1000
    assert len(read_rows(tmp_path / "logs")) == 20
    # A real step takes tens of milliseconds. The limit is loose for busy machines.
    assert seconds < 0.002


def test_cuda_request_without_a_gpu_is_refused(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ContractError, match="cuda was requested"):
        TrainingConfig(device="cuda").validate()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU and PyTorch build")
@pytest.mark.parametrize("stage", ["supervised", "imitation"])
def test_supervised_and_imitation_train_on_the_gpu(tmp_path, stage) -> None:
    config = supervised_config(tmp_path, device="cuda", stage=stage)
    if stage == "supervised":
        run_supervised(config)
        run_supervised(resumed(config, tmp_path, 3, "new"))
    else:
        demonstrations = write_views(tmp_path / "demo.jsonl", train=5, validation=0)
        run_imitation(replace(config, demonstration_path=str(demonstrations)))
    rows = read_rows(tmp_path / "logs")
    system = next(row["metrics"] for row in rows if row["event"] == "system")
    assert system["system/gpu_peak_allocated_mb"] > 0
    train = next(row["metrics"] for row in rows if row["event"] == "train")
    assert train["performance/backward_seconds"] > 0
    assert train["train/loss"] is not None


def write_blocks(root: Path, games: list[str], key: str = "blocks") -> Path:
    """A view directory whose top manifest lists only names and counts, as exports do."""
    entries = []
    for index, game in enumerate(games):
        name = f"block-{index:05d}"
        write_view_dir(root / name, [make_training_view(game)])
        entries.append({"name": name, "views": 1})
    manifest = {
        "schemaVersion": "literature-training-view/3",
        "datasetSchema": "literature-dataset/2",
        "views": len(games),
        key: entries,
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


@pytest.mark.parametrize("key", ["blocks", "sources"])
def test_fingerprint_covers_the_content_of_every_block(tmp_path, key) -> None:
    first = write_blocks(tmp_path / "first", ["a", "b"], key)
    other = write_blocks(tmp_path / "other", ["a", "c"], key)
    same_manifest = (first / "manifest.json").read_bytes() == (other / "manifest.json").read_bytes()
    assert same_manifest
    fingerprint = dataset_fingerprint(first)
    assert fingerprint is not None and re.fullmatch(r"[0-9a-f]{64}", fingerprint)
    assert dataset_fingerprint(other) != fingerprint
    assert dataset_fingerprint(write_blocks(tmp_path / "swapped", ["b", "a"], key)) != fingerprint
    # A block inside a merged dataset still counts.
    merged = []
    for source in (first, other):
        root = tmp_path / f"merged-{source.name}"
        root.mkdir()
        listing = {"sources": [{"name": f"../{source.name}", "views": 2}], "views": 2}
        (root / "manifest.json").write_text(json.dumps(listing), encoding="utf-8")
        merged.append(dataset_fingerprint(root))
    assert None not in merged and merged[0] != merged[1]


def test_fingerprint_survives_a_copy(tmp_path) -> None:
    source = write_blocks(tmp_path / "source", ["a", "b"])
    copy = tmp_path / "elsewhere" / "renamed"
    shutil.copytree(source, copy)
    for path in copy.rglob("*.jsonl"):
        os.utime(path, (1, 1))
    assert dataset_fingerprint(copy) == dataset_fingerprint(source)


def test_fingerprint_is_missing_when_a_block_is(tmp_path) -> None:
    root = write_blocks(tmp_path / "views", ["a", "b"])
    shutil.rmtree(root / "block-00001")
    assert dataset_fingerprint(root) is None
    assert dataset_fingerprint(tmp_path / "absent") is None
    (root / "manifest.json").write_text("[]", encoding="utf-8")
    assert dataset_fingerprint(root) is None
