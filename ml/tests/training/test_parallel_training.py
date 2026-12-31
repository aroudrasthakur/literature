"""Training on several games per update, stopped and continued."""

from __future__ import annotations

import json
import signal
import time

import pytest
import torch
from literature_ai.contracts.errors import ContractError
from literature_ai.training import runner
from literature_ai.training.checkpoints import latest_recovery_checkpoint, load_training_checkpoint
from literature_ai.training.config import TrainingConfig
from literature_ai.training.observability import is_uploaded_metric
from literature_ai.training.parallel import ParallelCollector
from literature_ai.training.population import OpponentPopulation, OpponentSpec
from tests.training.rl_helpers import DEVICES
from tests.training.test_mappo_recovery import (
    RUNS,
    UPDATES,
    assert_equal,
    assert_same_run,
    config_for,
    interrupt_update,
)

GAMES = 3


def _config(folder, stage: str, **changes) -> TrainingConfig:
    settings = dict(
        games_per_update=GAMES,
        parallel_environments=GAMES,
        bridge_workers=2,
        max_games=GAMES * UPDATES,
        value_normalization="running",
        batch_size=8,
    )
    if stage == "self_play":
        path = folder / "opponents.json"
        if not path.exists():
            members = [
                OpponentSpec("current", "current"),
                OpponentSpec("random-legal", "random", weight=0.5),
                OpponentSpec("bold", "heuristic", policy="heuristic-bold", weight=0.5),
            ]
            OpponentPopulation(members, snapshot_frequency=2).save(path)
        settings["opponent_population"] = str(path)
    return config_for(folder, stage, **{**settings, **changes})


def _assert_same(first, second) -> None:
    assert_same_run(first, second)
    left, right = (load_training_checkpoint(path)["extras"] for path in (first, second))
    assert_equal(left["valueNormalization"], right["valueNormalization"], "valueNormalization")


@pytest.fixture(scope="module", params=sorted(RUNS))
def whole(request, tmp_path_factory):
    folder = tmp_path_factory.mktemp("whole")
    result = RUNS[request.param](_config(folder, request.param))
    return request.param, folder / f"{request.param}.pt", result


def test_an_interrupted_run_ends_with_the_same_weights(whole, tmp_path, monkeypatch) -> None:
    stage, path, _result = whole

    def interrupted(finish):
        signal.raise_signal(signal.SIGINT)
        return finish()

    with monkeypatch.context() as patch:
        interrupt_update(patch, 2, interrupted)
        with pytest.raises(KeyboardInterrupt):
            RUNS[stage](_config(tmp_path, stage))
    assert load_training_checkpoint(latest_recovery_checkpoint(tmp_path, stage))["step"] == 2
    assert runner.resume(str(tmp_path), stage=stage)["updates"] == UPDATES - 2
    _assert_same(path, tmp_path / f"{stage}.pt")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_an_interrupted_cuda_run_ends_with_the_same_weights(tmp_path, monkeypatch) -> None:
    def config(folder):
        return _config(folder, "mappo", device="cuda", max_decisions=40)

    runner.run_mappo(config(tmp_path / "whole"))

    def interrupted(finish):
        signal.raise_signal(signal.SIGINT)
        return finish()

    with monkeypatch.context() as patch:
        interrupt_update(patch, 2, interrupted)
        with pytest.raises(KeyboardInterrupt):
            runner.run_mappo(config(tmp_path / "cut"))
    runner.resume(str(tmp_path / "cut"), stage="mappo")
    _assert_same(tmp_path / "whole" / "mappo.pt", tmp_path / "cut" / "mappo.pt")


@pytest.mark.parametrize("failure", ["killed", "time budget"])
def test_unfinished_games_are_played_again_from_the_start(
    whole, tmp_path, monkeypatch, failure
) -> None:
    stage, path, _result = whole
    original, calls = ParallelCollector._exchange, []

    def exchange(self, requests):
        answers = original(self, requests)
        opened = sum(request["op"] == "open" for request in requests) == GAMES
        calls.append(opened)
        # In the middle of the games of the third update.
        if sum(calls) == 3 and not opened:
            if failure == "killed":
                raise KeyboardInterrupt
            monkeypatch.setattr(time, "time", lambda now=time.time: now() + 10_000)
        return answers

    with monkeypatch.context() as patch:
        patch.setattr(ParallelCollector, "_exchange", exchange)
        if failure == "killed":
            with pytest.raises(KeyboardInterrupt):
                RUNS[stage](_config(tmp_path, stage))
        else:
            result = RUNS[stage](_config(tmp_path, stage))
            assert result["stop_reason"] == "time_budget"
    monkeypatch.undo()
    saved = load_training_checkpoint(latest_recovery_checkpoint(tmp_path, stage))
    # The two complete updates are kept. The games in progress were not counted.
    assert saved["step"] == 2 and saved["extras"]["progress"]["games"] == 2 * GAMES
    assert runner.resume(str(tmp_path), stage=stage)["updates"] == UPDATES - 2
    _assert_same(path, tmp_path / f"{stage}.pt")


def test_counters_and_metrics_cover_every_game(whole) -> None:
    stage, path, result = whole
    extras = load_training_checkpoint(path)["extras"]
    progress = extras["progress"]
    assert progress["games"] == GAMES * UPDATES
    assert progress["completed"] + progress["truncated"] == GAMES * UPDATES
    assert len(result["updates"]) == UPDATES
    lines = (path.parent / "logs").rglob("*.jsonl")
    rows = [json.loads(line) for file in lines for line in file.read_text().splitlines()]
    measured = [row for row in rows if "mappo/games" in json.dumps(row)]
    assert len(measured) == UPDATES
    text = json.dumps(measured[-1])
    for name in (
        "mappo/truncation_rate",
        "mappo/mean_episode_reward",
        "mappo/game_length_mean",
        "mappo/inference_batch_size",
        "mappo/value_spread",
        "performance/games_per_minute",
        "performance/bridge_seconds",
    ):
        assert name in text and is_uploaded_metric(name)
    if stage == "self_play":
        assert sum(extras["tally"]["opponents"].values()) == 6 * GAMES * UPDATES
        assert extras["tally"]["opponents"]["heuristic"] > 0


def test_the_last_update_respects_the_game_budget(tmp_path) -> None:
    result = runner.run_mappo(_config(tmp_path, "mappo", max_games=GAMES + 1))
    assert [update["return_std"] > 0 for update in result["updates"]] == [True, True]
    assert result["stop_reason"] == "game_budget"
    progress = load_training_checkpoint(tmp_path / "mappo.pt")["extras"]["progress"]
    assert progress["games"] == GAMES + 1


@pytest.mark.parametrize("device", DEVICES)
def test_complete_games_train_with_finite_losses(tmp_path, device) -> None:
    config = _config(
        tmp_path,
        "mappo",
        device=device,
        max_updates=2,
        max_decisions=1500,
        max_transitions_per_game=1500,
        batch_size=128,
        difficulty_distribution={},
    )
    result = runner.run_mappo(config)
    assert result["completed"] == 2 * GAMES and result["truncated"] == 0
    for update in result["updates"]:
        assert all(abs(value) < 1e6 for value in update.values())
        # Terminal rewards arrived, so returns reach the size of a won game.
        assert update["return_std"] > 20


def test_truncation_is_reported(tmp_path, capsys) -> None:
    runner.run_mappo(_config(tmp_path, "mappo", max_updates=3))
    errors = capsys.readouterr().err
    assert errors.count("games were cut before their end") == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"parallelEnvironments": 0},
        {"parallelEnvironments": 4, "gamesPerUpdate": 2},
        {"bridgeWorkers": 2},
        {"valueNormalization": "batch"},
        {"valueScale": 0},
    ],
)
def test_impossible_settings_are_refused(changes) -> None:
    with pytest.raises(ContractError):
        TrainingConfig.from_dict({"stage": "mappo", **changes})


def test_mappo_refuses_opponents_that_it_would_ignore(tmp_path) -> None:
    with pytest.raises(ContractError, match="opponentPopulation"):
        runner.run_mappo(_config(tmp_path, "mappo", opponent_population="opponents.json"))
