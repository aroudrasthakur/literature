from __future__ import annotations

import pytest
from literature_ai.contracts.errors import ContractError
from literature_ai.training.config import TrainingConfig, configure_runtime, seat_rng_streams
from literature_ai.training.rewards import RewardConfig, RewardTracker


def test_training_config_loads_smoke_defaults() -> None:
    config = TrainingConfig.load("configs/training/smoke.json")
    assert config.device == "cpu"
    assert config.freeze_belief_encoder
    streams = configure_runtime(config)
    assert streams.python.random() == configure_runtime(config).python.random()
    seats = seat_rng_streams(config.seed)
    assert seats["A1"].python.random() != seats["B1"].python.random()


def test_r2_shaping_cannot_be_enabled() -> None:
    config = RewardConfig(
        name="r2",
        terminal_win=100,
        terminal_loss=-100,
        own_set_award=5,
        opponent_set_award=-5,
        shaping_enabled=True,
    )
    with pytest.raises(ContractError):
        config.validate()


def test_terminal_and_set_rewards_are_shared_and_not_double_counted() -> None:
    tracker = RewardTracker(RewardConfig.load("r1"))
    first = tracker.rewards_for_transition(
        [{"setId": 1, "winningTeamId": "A"}],
        False,
        None,
        False,
    )
    second = tracker.rewards_for_transition(
        [{"setId": 1, "winningTeamId": "A"}],
        False,
        None,
        False,
    )
    assert first["A1"] == first["A2"] == first["A3"] == 5.0
    assert first["B1"] == -5.0
    assert second["A1"] == 0.0
    terminal = tracker.rewards_for_transition(
        [{"setId": 1, "winningTeamId": "A"}],
        True,
        "A",
        False,
    )
    assert terminal["A1"] == 100.0
    truncated = RewardTracker(RewardConfig.load("r0")).rewards_for_transition(
        [],
        False,
        None,
        True,
    )
    assert truncated["A1"] == 0.0


def test_empty_handed_teammates_still_receive_terminal_reward() -> None:
    tracker = RewardTracker(RewardConfig.load("r0"))
    rewards = tracker.rewards_for_transition([], True, "B", False)
    assert rewards["A1"] == rewards["A2"] == rewards["A3"] == -100.0
    assert rewards["B1"] == rewards["B2"] == rewards["B3"] == 100.0


def test_sacrifice_is_not_automatically_penalized() -> None:
    tracker = RewardTracker(RewardConfig.load("r1"))
    rewards = tracker.rewards_for_transition(
        [{"setId": 2, "winningTeamId": "B"}],
        False,
        None,
        False,
    )
    assert rewards["A1"] == -5.0
    truncated_finish = RewardTracker(RewardConfig.load("r0")).rewards_for_transition(
        [],
        True,
        "A",
        True,
    )
    assert truncated_finish["A1"] == 0.0


def test_invalid_training_config_is_rejected() -> None:
    with pytest.raises(ContractError):
        TrainingConfig.from_dict({"stage": "unknown"})
    with pytest.raises(ContractError):
        TrainingConfig.from_dict({"jointEncoderTraining": True, "freezeBeliefEncoder": True})
    with pytest.raises(ContractError):
        TrainingConfig.from_dict({"learningRate": -0.1})
    with pytest.raises(ContractError):
        TrainingConfig.from_dict({"gamma": 1.5})
    with pytest.raises(ContractError):
        TrainingConfig.from_dict({"unknownField": 1})
    with pytest.raises(ContractError):
        TrainingConfig.from_dict(
            {"stage": "mappo", "allowRandomInit": False, "initializationMode": "from_scratch"}
        )
