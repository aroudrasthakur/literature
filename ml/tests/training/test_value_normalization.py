"""Only the scale of the critic's targets may change, never rewards or advantages."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from literature_ai.contracts.errors import ContractError
from literature_ai.training import runner
from literature_ai.training.advantages import compute_rollout_advantages
from literature_ai.training.checkpoints import load_training_checkpoint
from literature_ai.training.value_normalization import ValueNormalizer
from tests.training.rl_helpers import play
from tests.training.test_mappo_recovery import UPDATES, assert_equal, config_for


@pytest.fixture(scope="module")
def cut_game():
    return play(decisions=30)[1]


def _trained(mode: str) -> ValueNormalizer:
    normalizer = ValueNormalizer(mode, 50.0)
    normalizer.update(np.array([-100.0, 20.0, 140.0]))
    normalizer.update(np.array([0.0, 60.0]))
    return normalizer


@pytest.mark.parametrize("mode", ["none", "fixed", "running"])
def test_predictions_return_to_reward_units(mode) -> None:
    normalizer = _trained(mode)
    returns = np.array([-120.0, 0.0, 87.5])
    normal = normalizer.normalize(returns)
    assert [normalizer.denormalize(value) for value in normal] == pytest.approx(returns.tolist())
    restored = ValueNormalizer(mode, 50.0)
    restored.restore(normalizer.state())
    assert restored.normalize(returns).tolist() == normal.tolist()


def test_running_statistics_follow_the_returns() -> None:
    normalizer = ValueNormalizer("running")
    returns = np.array([10.0, 30.0])
    normalizer.update(returns)
    # The first update already counts in full.
    assert (normalizer.center, normalizer.spread) == pytest.approx((20.0, 10.0))
    normalizer.update(np.full(4, 7.0))
    assert 7.0 < normalizer.center < 20.0
    constant = ValueNormalizer("running")
    constant.update(np.zeros(3))
    assert np.isfinite(constant.normalize(np.array([1.0]))).all()
    with pytest.raises(ContractError):
        constant.update(np.array([np.nan]))


@pytest.mark.parametrize("mode", ["fixed", "running"])
def test_advantages_do_not_depend_on_the_scale(cut_game, mode) -> None:
    """A critic that predicts the same values on another scale gives the same advantages."""
    _records, advantages, returns = compute_rollout_advantages(cut_game, 0.99, 0.95)
    normalizer = _trained(mode)
    kept = [record.old_value for record in cut_game.records]
    bootstrap = dict(cut_game.bootstrap_values)
    try:
        for record in cut_game.records:
            record.old_value = float(normalizer.normalize(np.array(record.old_value)))
        cut_game.bootstrap_values = {
            seat: float(normalizer.normalize(np.array(value))) for seat, value in bootstrap.items()
        }
        _records, scaled, targets = compute_rollout_advantages(cut_game, 0.99, 0.95, normalizer)
    finally:
        for record, value in zip(cut_game.records, kept, strict=True):
            record.old_value = value
        cut_game.bootstrap_values = bootstrap
    assert scaled.tolist() == pytest.approx(advantages.tolist(), abs=1e-6)
    assert targets.tolist() == pytest.approx(returns.tolist(), abs=1e-6)


def test_the_default_keeps_the_raw_scale(cut_game) -> None:
    plain = compute_rollout_advantages(cut_game, 0.99, 0.95)
    default = compute_rollout_advantages(cut_game, 0.99, 0.95, ValueNormalizer())
    assert plain[1].tolist() == default[1].tolist() and plain[2].tolist() == default[2].tolist()


def test_a_critic_keeps_its_scale_through_resume_and_the_next_stage(tmp_path) -> None:
    first = config_for(tmp_path / "rl", "mappo", max_updates=1, value_normalization="running")
    runner.run_mappo(first)
    path = tmp_path / "rl" / "mappo.pt"
    saved = load_training_checkpoint(path)["extras"]["valueNormalization"]
    assert saved["mode"] == "running" and saved["weight"] > 0
    with pytest.raises(ContractError, match="valueNormalization"):
        runner.resume(str(path), overrides={"valueNormalization": "none"})

    def self_play(mode: str):
        return config_for(
            tmp_path / mode,
            "self_play",
            max_updates=1,
            value_normalization=mode,
            initialization_mode="stage_init",
            init_checkpoint=str(path),
        )

    with pytest.raises(ContractError, match="critic was trained with valueNormalization running"):
        runner.run_self_play(self_play("none"))
    runner.run_self_play(self_play("running"))
    after = load_training_checkpoint(tmp_path / "running" / "self_play.pt")["extras"]
    assert after["valueNormalization"]["weight"] > saved["weight"]


def test_checkpoints_from_before_these_settings_resume(tmp_path) -> None:
    runner.run_mappo(config_for(tmp_path / "whole", "mappo"))
    runner.run_mappo(config_for(tmp_path / "old", "mappo", max_updates=2))
    path = tmp_path / "old" / "mappo.pt"
    payload = torch.load(path, weights_only=False)
    for name in (
        "parallelEnvironments bridgeWorkers gamesPerUpdate valueNormalization valueScale"
    ).split():
        del payload["trainingConfig"][name]
    del payload["extras"]["valueNormalization"]
    torch.save(payload, path)
    with pytest.raises(ContractError, match="gamesPerUpdate"):
        runner.resume(str(path), overrides={"gamesPerUpdate": 2})
    assert runner.resume(str(path))["updates"] == 2
    whole = load_training_checkpoint(tmp_path / "whole" / "mappo.pt")
    resumed = load_training_checkpoint(path)
    assert resumed["step"] == UPDATES
    for part in ("actor", "critic"):
        assert_equal(whole[part], resumed[part], part)
