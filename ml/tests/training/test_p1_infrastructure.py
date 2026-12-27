from __future__ import annotations

import random

import pytest
import torch
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.memory import DifficultyConfig, MemoryConfig
from literature_ai.environments.pettingzoo_env import LiteratureAECEnv
from literature_ai.models.config import ModelConfig
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training.checkpoints import (
    load_training_checkpoint,
    restore_training_checkpoint,
    save_training_checkpoint,
)
from literature_ai.training.config import TrainingConfig
from literature_ai.training.curriculum import CurriculumConfig, CurriculumScheduler
from literature_ai.training.evaluation import evaluate_checkpoint
from literature_ai.training.population import OpponentPopulation, OpponentSpec
from literature_ai.training.rewards import RewardConfig, RewardTracker
from literature_ai.training.rollouts import collect_policy_rollout
from literature_ai.training.runner import run_self_play
from literature_ai.training.self_play import (
    assign_match_controllers,
    build_match_runtime,
    build_seat_agents,
    current_policy_seats,
)


def test_population_weights_and_restore(tmp_path) -> None:
    population = OpponentPopulation(max_size=4)
    population.add(OpponentSpec("current", "current", weight=1.0))
    population.add(OpponentSpec("random-legal", "random", weight=1.0))
    path = tmp_path / "population.json"
    population.save(path)
    restored = OpponentPopulation.load(path)
    assert [member.kind for member in restored.members] == ["current", "random"]
    sampled = restored.sample(0, random.Random(1))
    assert sampled.kind in {"current", "random"}


def test_mixed_opponent_rollout_executes_random_agents() -> None:
    config = TrainingConfig(
        max_decisions=4, max_transitions_per_game=10, seed=9, allow_random_init=True
    )
    population = OpponentPopulation()
    population.add(OpponentSpec("current", "current"))
    population.add(OpponentSpec("random-legal", "random"))
    assignment = assign_match_controllers(population, 0, rotation=0)
    controlled = current_policy_seats(assignment)
    assert controlled
    assert controlled != set(assignment)
    agents = build_seat_agents(9, 100, ModelConfig())
    policy = TrainablePolicy(agents["A1"].transformer, agents["A1"].actor, agents["A1"].critic)
    match_agents, controllers, controlled = build_match_runtime(
        assignment,
        policy,
        agents,
        config,
        torch.device("cpu"),
        {},
        {seat: random.Random(9 + index) for index, seat in enumerate(assignment)},
    )
    env = LiteratureAECEnv(max_transitions=10)
    try:
        buffer = collect_policy_rollout(
            env,
            match_agents,
            policy,
            RewardTracker(RewardConfig.load("r1")),
            config,
            "mixed",
            random.Random(9),
            torch.device("cpu"),
            current_policy_seats=controlled,
            seed=9,
            controllers=controllers,
        )
        assert buffer.records
        assert any(not record.current_policy for record in buffer.records)
        assert any(record.current_policy for record in buffer.records)
        assert match_agents["A1"].memory is not match_agents["B1"].memory
    finally:
        env.close()


def test_curriculum_does_not_progress_without_evaluation() -> None:
    scheduler = CurriculumScheduler(CurriculumConfig.load("standard"))
    assert scheduler.current_stage() == "random"
    assert scheduler.record_evaluation(1, 1) is False
    assert scheduler.current_stage() == "random"
    assert scheduler.record_evaluation(1, 1) is True
    assert scheduler.current_stage() == "mixed"


def test_difficulty_changes_memory_capacity() -> None:
    config = MemoryConfig()
    assert config.capacity_for(100) is None
    assert config.capacity_for(0) == 8
    DifficultyConfig(100).validate()
    with pytest.raises(ContractError):
        DifficultyConfig(101).validate()


def test_checkpoint_compatibility_and_atomic_round_trip(tmp_path) -> None:
    agents = build_seat_agents(2, 100, ModelConfig())
    policy = TrainablePolicy(agents["A1"].transformer, agents["A1"].actor, agents["A1"].critic)
    path = tmp_path / "stage.pt"
    save_training_checkpoint(
        path, policy, TrainingConfig(stage="supervised"), policy.config, 1, "v"
    )
    payload = load_training_checkpoint(path, expected_stage="supervised")
    assert payload["checkpointVersion"] == 2
    restore_training_checkpoint(path, policy, expected_stage="supervised")
    with pytest.raises(ContractError):
        load_training_checkpoint(path, expected_stage="mappo")


def test_evaluation_does_not_update_parameters(tmp_path) -> None:
    result = evaluate_checkpoint(
        None,
        {
            "seed": 11,
            "maxGames": 1,
            "maxDecisions": 3,
            "maxTransitionsPerGame": 8,
            "includeRandom": True,
        },
        tmp_path,
    )
    assert result["summary"]["parameters_unchanged"] is True
    assert result["summary"]["matches"] >= 1
    assert result["summary"]["evaluated_win_rate"] is None or isinstance(
        result["summary"]["evaluated_win_rate"], float
    )
    assert (tmp_path / "evaluation.json").exists()


def test_self_play_smoke_runs_mixed_controllers(tmp_path) -> None:
    config = TrainingConfig(
        stage="self_play",
        seed=4,
        max_decisions=3,
        max_updates=1,
        max_games=1,
        max_transitions_per_game=8,
        ppo_epochs=1,
        batch_size=2,
        wall_clock_seconds=90,
        checkpoint_dir=str(tmp_path / "ckpt"),
        log_dir=str(tmp_path / "logs"),
        allow_random_init=True,
        curriculum_config="smoke",
    )
    result = run_self_play(config)
    assert result["updates"]
    assert (tmp_path / "ckpt" / "self_play.pt").exists()
