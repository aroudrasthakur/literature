"""Periodic checkpoints, exact resuming and the checks before a run."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
from literature_ai.contracts.errors import ContractError
from literature_ai.training import checkpoints, runner
from literature_ai.training.checkpoints import load_training_checkpoint
from literature_ai.training.config import TrainingConfig
from tests.training.observability_helpers import read_rows
from tests.training.test_record_streaming import make_rows, write_blocks

DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    ),
]
RUN = {"supervised": runner.run_supervised, "imitation": runner.run_imitation}


@pytest.fixture(scope="module")
def model(tmp_path_factory) -> str:
    """The small model with dropout, so that the random state matters."""
    settings = json.loads(Path("configs/model/small.json").read_text(encoding="utf-8"))
    path = tmp_path_factory.mktemp("model") / "dropout.json"
    path.write_text(json.dumps({**settings, "dropout": 0.2}), encoding="utf-8")
    return str(path)


@pytest.fixture(scope="module")
def views(tmp_path_factory) -> Path:
    blocks = [
        make_rows("a", 3, per_game=5) + make_rows("v", 1, "validation", per_game=6),
        make_rows("b", 3, per_game=5),
    ]
    return write_blocks(tmp_path_factory.mktemp("views"), blocks)


def config_for(
    folder: Path, stage: str, path: Path, model: str, device: str = "cpu", **changes: Any
) -> TrainingConfig:
    options: dict[str, Any] = {
        "stage": stage,
        "device": device,
        "supervised_epochs": 3,
        "batch_size": 4,
        "early_stopping_patience": 10,
        "shuffle_buffer": 12,
        "freeze_belief_encoder": False,
        "model_config_path": model,
        "checkpoint_dir": str(folder / "checkpoints"),
        "log_dir": str(folder / "logs"),
        "allow_overwrite": False,
    }
    if stage == "supervised":
        options["dataset_path"] = str(path)
    else:
        options["demonstration_path"] = options["validation_demonstration_path"] = str(path)
    return TrainingConfig(**{**options, **changes})


def assert_same(left: Any, right: Any, where: str = "") -> None:
    if torch.is_tensor(left):
        assert torch.equal(left, right), where
    elif isinstance(left, dict):
        assert left.keys() == right.keys(), where
        for name in left:
            assert_same(left[name], right[name], f"{where}.{name}")
    elif isinstance(left, list | tuple):
        assert len(left) == len(right), where
        for number, (one, two) in enumerate(zip(left, right, strict=True)):
            assert_same(one, two, f"{where}[{number}]")
    elif isinstance(left, float) and math.isnan(left):
        assert math.isnan(right), where
    else:
        assert left == right, where


def final_state(folder: Path, name: str) -> dict[str, Any]:
    saved = load_training_checkpoint(folder / "checkpoints" / f"{name}.pt")
    names = ("transformer", "actor", "critic", "rng", "step", "epoch")
    kept = {name: saved[name] for name in names}
    # Holds an array. Training draws nothing from this generator.
    del kept["rng"]["numpy"]
    kept |= {name: value for name, value in saved.items() if name.endswith("Optimizer")}
    skipped = {"observability", "bestCheckpoint", "latestCheckpoint"}
    kept["extras"] = {k: v for k, v in saved["extras"].items() if k not in skipped}
    return kept


def stop_after(monkeypatch, saves: int) -> None:
    """Interrupt the run right after it has written its n-th checkpoint."""
    save = checkpoints.save_training_checkpoint
    count = []

    def interrupted(*args, **options):
        save(*args, **options)
        count.append(1)
        if len(count) == saves:
            raise KeyboardInterrupt

    monkeypatch.setattr(runner, "save_training_checkpoint", interrupted)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("stage", ["supervised", "imitation"])
@pytest.mark.parametrize("steps", [None, 3])
def test_a_resumed_run_ends_exactly_like_an_uninterrupted_one(
    tmp_path, monkeypatch, views, model, device, stage, steps
) -> None:
    whole, parts = tmp_path / "whole", tmp_path / "parts"
    options = {"device": device, "checkpoint_every_steps": steps}
    RUN[stage](config_for(whole, stage, views, model, **options))
    with monkeypatch.context() as patch:
        # With steps, the second file is written in the middle of the first epoch.
        stop_after(patch, 1 if steps is None else 2)
        with pytest.raises(KeyboardInterrupt):
            RUN[stage](config_for(parts, stage, views, model, **options))
    latest = parts / "checkpoints" / f"{stage}-latest.pt"
    saved = load_training_checkpoint(latest)
    assert (saved["extras"]["minibatch"] > 0) == (steps is not None)
    runner.resume(str(latest))
    for name in (stage, f"{stage}-latest"):
        assert_same(final_state(whole, name), final_state(parts, name), name)


@pytest.mark.parametrize("stage", ["supervised", "imitation"])
def test_other_data_or_settings_are_refused_on_resume(
    tmp_path, monkeypatch, views, model, stage
) -> None:
    config = config_for(tmp_path, stage, views, model, supervised_epochs=1)
    RUN[stage](config)
    latest = str(tmp_path / "checkpoints" / f"{stage}-latest.pt")
    other = write_blocks(tmp_path / "other", [make_rows("n", 2) + make_rows("m", 1, "validation")])

    def never(*_args):
        raise AssertionError("the data was read before the check")

    path_name = "datasetPath" if stage == "supervised" else "demonstrationPath"
    with monkeypatch.context() as patch:
        patch.setattr("literature_ai.training.data_plan.ViewIndex", never)
        for changes, message in (
            ({path_name: str(other)}, "dataset changed"),
            ({"seed": 8, "batchSize": 2}, "cannot change seed, batchSize"),
            ({"maxTrainRecords": 5}, "cannot change maxTrainRecords"),
            ({"shuffleBuffer": 0}, "cannot change shuffleBuffer"),
        ):
            with pytest.raises(ContractError, match=message):
                runner.resume(latest, overrides=changes)
    # More epochs, and a copy of the same data, are fine.
    copy = write_blocks(
        tmp_path / "copy",
        [
            [
                json.loads(line)
                for line in (views / f"block-{number}" / "part-00000.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            for number in (0, 1)
        ],
    )
    moved = {path_name: str(copy)}
    if stage == "imitation":
        moved["validationDemonstrationPath"] = str(copy)
    assert runner.resume(latest, overrides={**moved, "supervisedEpochs": 2})["epoch"] == 2


@pytest.mark.parametrize("stage", ["supervised", "imitation"])
@pytest.mark.parametrize("name", ["", "-latest"])
def test_existing_results_stop_a_run_before_it_reads_data(
    tmp_path, monkeypatch, views, model, stage, name
) -> None:
    config = config_for(tmp_path, stage, views, model)
    existing = tmp_path / "checkpoints" / f"{stage}{name}.pt"
    existing.parent.mkdir()
    existing.write_bytes(b"earlier result")
    monkeypatch.setattr("literature_ai.training.data_plan.ViewIndex", None)
    with pytest.raises(ContractError, match="refusing to overwrite"):
        RUN[stage](config)
    assert existing.read_bytes() == b"earlier result"


def test_an_interrupted_write_keeps_the_previous_checkpoint(tmp_path, monkeypatch) -> None:
    path = tmp_path / "state.pt"
    checkpoints._atomic_save(path, {"value": 1})

    def cut_off(_payload, handle):
        handle.write(b"half a file")
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", cut_off)
        with pytest.raises(OSError, match="disk full"):
            checkpoints._atomic_save(path, {"value": 2})
    assert torch.load(path) == {"value": 1}
    assert [item.name for item in tmp_path.iterdir()] == ["state.pt"]


def test_a_briefly_locked_checkpoint_is_replaced(tmp_path, monkeypatch) -> None:
    path = tmp_path / "state.pt"
    replace_file, attempts = Path.replace, []

    def locked_twice(self, target):
        attempts.append(1)
        if len(attempts) < 3:
            raise PermissionError("in use")
        return replace_file(self, target)

    monkeypatch.setattr(Path, "replace", locked_twice)
    monkeypatch.setattr(checkpoints.time, "sleep", lambda _seconds: None)
    checkpoints._atomic_save(path, {"value": 1})
    assert torch.load(path) == {"value": 1}


def test_checkpoint_frequency_counts_epochs_and_always_saves_the_last(
    tmp_path, views, model
) -> None:
    config = config_for(
        tmp_path, "imitation", views, model, supervised_epochs=5, checkpoint_frequency=2
    )
    runner.run_imitation(config)
    saved = [row for row in read_rows(tmp_path / "logs") if row["event"] == "checkpoint"]
    epochs = [row["epoch"] for row in saved if row["kind"] == "latest:imitation-latest.pt"]
    assert epochs == [2, 4, 5]


def test_an_early_stopped_run_stays_stopped(tmp_path, views, model) -> None:
    config = config_for(
        tmp_path,
        "supervised",
        views,
        model,
        learning_rate=0.5,
        supervised_epochs=12,
        early_stopping_patience=1,
    )
    ended = runner.run_supervised(config)
    assert ended["epoch"] < 12
    again = runner.run_supervised(
        replace(
            config,
            allow_overwrite=True,
            initialization_mode="resume",
            resume_checkpoint=str(tmp_path / "checkpoints" / "supervised-latest.pt"),
        )
    )
    assert again["epoch"] == ended["epoch"]
    assert again["history"] == ended["history"]


def test_command_line_settings(tmp_path, views, model, capsys) -> None:
    config = config_for(tmp_path, "supervised", views, model)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config.to_dict()), encoding="utf-8")
    arguments = ["--stage", "supervised", "--config", str(path)]
    limited = ["--set", "maxTrainRecords=8", "--set", "supervisedEpochs=1"]
    assert runner.main([*arguments, *limited]) == 0
    assert "train: 8 records selected of" in capsys.readouterr().err
    latest = str(tmp_path / "checkpoints" / "supervised-latest.pt")
    assert runner.main(["--resume", latest, "--set", "supervisedEpochs=2"]) == 0
    assert json.loads(capsys.readouterr().out)["epoch"] == 2
    for wrong in ("maxTrainRecords", "stage=mappo", "unknownField=1"):
        with pytest.raises(ContractError):
            runner.main([*arguments, "--set", wrong])
