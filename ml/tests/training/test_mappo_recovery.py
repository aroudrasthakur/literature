"""A stopped run must end with exactly the weights of a run that was never stopped."""

from __future__ import annotations

import signal
from pathlib import Path

import pytest
import torch
from literature_ai.contracts.errors import ContractError
from literature_ai.training import runner
from literature_ai.training.checkpoints import (
    latest_recovery_checkpoint,
    load_training_checkpoint,
    save_training_checkpoint,
)
from literature_ai.training.config import TrainingConfig
from literature_ai.training.population import OpponentPopulation, OpponentSpec
from literature_ai.training.production import ProductionConfig
from tests.training.rl_helpers import DEVICES, SMALL_MODEL, small_policy

UPDATES = 4
RUNS = {"mappo": runner.run_mappo, "self_play": runner.run_self_play}


def config_for(folder: Path, stage: str, **changes) -> TrainingConfig:
    settings = dict(
        stage=stage,
        seed=6,
        max_decisions=5,
        max_updates=UPDATES,
        max_games=UPDATES,
        max_transitions_per_game=12,
        ppo_epochs=2,
        batch_size=2,
        wall_clock_seconds=300,
        difficulty_distribution={"100": 0.5, "20": 0.5},
        checkpoint_dir=str(folder),
        log_dir=str(folder / "logs"),
        checkpoint_every_steps=1,
        model_config_path=SMALL_MODEL,
    )
    return TrainingConfig(**{**settings, **changes})


def assert_equal(left, right, where: str = "") -> None:
    if torch.is_tensor(left):
        assert torch.equal(left, right), where
    elif isinstance(left, dict):
        assert left.keys() == right.keys(), where
        for key in left:
            assert_equal(left[key], right[key], f"{where}.{key}")
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right), where
        for index, pair in enumerate(zip(left, right, strict=True)):
            assert_equal(*pair, f"{where}[{index}]")
    else:
        assert left == right, where


def assert_same_run(first: Path, second: Path) -> None:
    left, right = load_training_checkpoint(first), load_training_checkpoint(second)
    assert left["step"] == right["step"] == UPDATES
    for part in ("transformer", "actor", "critic", "actorOptimizer", "criticOptimizer"):
        assert_equal(left[part], right[part], part)
    for part in ("difficultySampler", "progress", "opponentRng", "curriculumState", "tally"):
        assert_equal(left["extras"].get(part), right["extras"].get(part), part)
    assert_equal(left["rng"].get("seats"), right["rng"].get("seats"), "seats")


@pytest.fixture(scope="module", params=sorted(RUNS))
def uninterrupted(request, tmp_path_factory):
    folder = tmp_path_factory.mktemp("whole")
    RUNS[request.param](config_for(folder, request.param))
    return request.param, folder / f"{request.param}.pt"


def interrupt_update(monkeypatch, number: int, inject) -> None:
    """Call `inject(finish)` in place of the optimization of one update."""
    original, calls = runner._optimize_buffer, []

    def optimize(*args, **options):
        calls.append(1)
        if len(calls) == number:
            return inject(lambda: original(*args, **options))
        return original(*args, **options)

    monkeypatch.setattr(runner, "_optimize_buffer", optimize)


def test_an_interrupt_waits_for_the_update_and_resumes_exactly(
    uninterrupted, tmp_path, monkeypatch
) -> None:
    stage, whole = uninterrupted

    def interrupted_while_optimizing(finish):
        signal.raise_signal(signal.SIGINT)
        return finish()

    handler = signal.getsignal(signal.SIGINT)
    with monkeypatch.context() as patch:
        interrupt_update(patch, 2, interrupted_while_optimizing)
        with pytest.raises(KeyboardInterrupt):
            RUNS[stage](config_for(tmp_path, stage))
    assert signal.getsignal(signal.SIGINT) is handler
    latest = latest_recovery_checkpoint(tmp_path, stage)
    assert load_training_checkpoint(latest)["step"] == 2
    assert load_training_checkpoint(tmp_path / f"{stage}-latest.pt")["step"] == 2
    # Only what is left of the budget is run.
    assert runner.resume(str(tmp_path), stage=stage)["updates"] == UPDATES - 2
    assert_same_run(whole, tmp_path / f"{stage}.pt")


def test_a_crash_inside_an_update_falls_back_to_the_last_boundary(
    uninterrupted, tmp_path, monkeypatch
) -> None:
    stage, whole = uninterrupted

    def crash(finish):
        finish()  # The weights have changed, but the update is not recorded yet.
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        interrupt_update(patch, 3, crash)
        with pytest.raises(KeyboardInterrupt):
            RUNS[stage](config_for(tmp_path, stage))
    assert load_training_checkpoint(latest_recovery_checkpoint(tmp_path, stage))["step"] == 2
    assert runner.resume(str(tmp_path), stage=stage)["updates"] == UPDATES - 2
    assert_same_run(whole, tmp_path / f"{stage}.pt")


def test_a_game_cut_by_the_time_limit_is_played_again(uninterrupted, tmp_path, monkeypatch) -> None:
    stage, whole = uninterrupted
    original, calls = runner.collect_policy_rollout, []

    def collect(*args, **options):
        calls.append(1)
        # Out of time in the third game, after the run has drawn its opponents and ratings.
        return original(*args, **{**options, "deadline": 0.0} if len(calls) == 3 else options)

    with monkeypatch.context() as patch:
        patch.setattr(runner, "collect_policy_rollout", collect)
        result = RUNS[stage](config_for(tmp_path, stage))
    assert result["stop_reason"] == "time_budget" and len(result["updates"]) == 2
    assert runner.resume(str(tmp_path / f"{stage}.pt"))["updates"] == UPDATES - 2
    assert_same_run(whole, tmp_path / f"{stage}.pt")


def test_a_finished_run_gets_a_new_budget(uninterrupted, tmp_path) -> None:
    stage, whole = uninterrupted
    overrides = {"checkpointDir": str(tmp_path), "logDir": str(tmp_path / "logs")}
    # Overriding the budget asks for that many more updates.
    result = runner.resume(str(whole), overrides={**overrides, "maxUpdates": 1})
    assert result["updates"] == 1
    assert load_training_checkpoint(tmp_path / f"{stage}.pt")["step"] == UPDATES + 1


def test_a_resume_refuses_other_settings(uninterrupted) -> None:
    _stage, whole = uninterrupted
    with pytest.raises(ContractError, match="gamma"):
        runner.resume(str(whole), overrides={"gamma": 0.5})
    with pytest.raises(ContractError, match="rewardConfig"):
        runner.resume(str(whole), overrides={"rewardConfig": "r0"})


def test_settings_that_would_be_ignored_are_refused(tmp_path) -> None:
    for settings in ({"lr_schedule": "cosine"}, {"precision": "auto"}, {"warmup_steps": 5}):
        config = config_for(tmp_path, "mappo", production=ProductionConfig(**settings))
        with pytest.raises(ContractError, match="supports only"):
            runner.run_mappo(config)


def test_a_resumed_population_keeps_its_settings(tmp_path) -> None:
    population = OpponentPopulation(max_size=5, snapshot_frequency=3)
    population.add(OpponentSpec("current", "current"))
    population.save(tmp_path / "opponents.json")
    config = config_for(
        tmp_path, "self_play", max_updates=1, opponent_population=str(tmp_path / "opponents.json")
    )
    runner.run_self_play(config)
    runner.resume(str(tmp_path / "self_play.pt"))
    state = load_training_checkpoint(tmp_path / "self_play.pt")["extras"]["populationState"]
    assert (state["maxSize"], state["snapshotFrequency"]) == (5, 3)


@pytest.mark.parametrize("device", DEVICES)
def test_mappo_starts_from_an_imitation_checkpoint(tmp_path, device) -> None:
    policy, _agents = small_policy(9)
    source = tmp_path / "imitation.pt"
    imitation = config_for(tmp_path, "imitation")
    save_training_checkpoint(source, policy, imitation, policy.config, 1, "imitation")
    before = source.read_bytes()
    config = config_for(
        tmp_path / "rl",
        "mappo",
        device=device,
        max_updates=2,
        initialization_mode="stage_init",
        init_checkpoint=str(source),
        allow_random_init=False,
    )
    runner.run_mappo(config)
    trained = load_training_checkpoint(tmp_path / "rl" / "mappo.pt")
    assert_equal(trained["transformer"], policy.transformer.state_dict())
    assert not torch.equal(
        trained["actor"]["scorer.0.weight"], policy.actor.state_dict()["scorer.0.weight"]
    )
    # A checkpoint written on one device can continue on it.
    assert runner.resume(str(tmp_path / "rl" / "mappo-1.pt"))["updates"] == 1
    assert_equal(
        trained["actor"], load_training_checkpoint(tmp_path / "rl" / "mappo.pt")["actor"], "actor"
    )
    assert source.read_bytes() == before


def test_the_encoder_has_its_own_learning_rate(tmp_path) -> None:
    policy, _agents = small_policy()
    config = config_for(
        tmp_path,
        "joint_finetuning",
        freeze_belief_encoder=False,
        joint_encoder_training=True,
        actor_learning_rate=1e-3,
        encoder_learning_rate=1e-5,
    )
    actor, _critic = runner._rl_optimizers(policy, config)
    assert [group["lr"] for group in actor.param_groups] == [1e-3, 1e-5]
    result = runner.run_joint_finetuning(config)
    assert len(result["updates"]) == UPDATES
    assert latest_recovery_checkpoint(tmp_path, "joint_finetuning").name == "mappo-4.pt"
