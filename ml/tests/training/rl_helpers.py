"""Shared pieces of the reinforcement learning tests."""

from __future__ import annotations

import random

import pytest
import torch
from literature_ai.environments.pettingzoo_env import LiteratureAECEnv
from literature_ai.models.config import ModelConfig
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training.config import TrainingConfig
from literature_ai.training.rewards import RewardConfig, RewardTracker
from literature_ai.training.rollout_buffer import RolloutBuffer
from literature_ai.training.rollouts import collect_policy_rollout
from literature_ai.training.self_play import build_seat_agents

SMALL_MODEL = "configs/model/small.json"
DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available"),
    ),
]


def small_policy(seed: int = 3, ratings: dict[str, int] | None = None):
    agents = build_seat_agents(seed, 100, ModelConfig.load(SMALL_MODEL), ratings)
    first = agents["A1"]
    return TrainablePolicy(first.transformer, first.actor, first.critic), agents


def play(
    device: str = "cpu",
    seed: int = 3,
    decisions: int = 12,
    transitions: int = 1500,
    ratings: dict[str, int] | None = None,
    env: LiteratureAECEnv | None = None,
    **options,
) -> tuple[TrainablePolicy, RolloutBuffer, TrainingConfig]:
    config = TrainingConfig(
        stage="mappo",
        device=device,
        seed=seed,
        max_decisions=decisions,
        max_transitions_per_game=transitions,
        batch_size=32,
        ppo_epochs=2,
    )
    policy, agents = small_policy(seed, ratings)
    policy.to(device)
    owned = env is None
    env = env or LiteratureAECEnv(transitions)
    try:
        buffer = collect_policy_rollout(
            env,
            agents,
            policy,
            RewardTracker(RewardConfig.load("r1")),
            config,
            "test",
            random.Random(seed),
            torch.device(device),
            **options,
        )
    finally:
        if owned:
            env.close()
    return policy, buffer, config
