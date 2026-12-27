from __future__ import annotations

import time

import torch

from literature_ai.inference.agent import LiteratureAgent
from literature_ai.models.transformer import count_parameters


def parameter_report(agent: LiteratureAgent) -> dict[str, int]:
    transformer = count_parameters(agent.transformer)
    actor = count_parameters(agent.actor)
    critic = count_parameters(agent.critic)
    return {
        "transformer": transformer,
        "actor": actor,
        "critic": critic,
        "actor_total": transformer + actor,
        "training_total": transformer + actor + critic,
    }


def measure_forward_latency(
    agent: LiteratureAgent,
    observation: dict,
    repeats: int = 8,
) -> dict[str, float]:
    agent.observe(observation)
    started = time.perf_counter()
    for _ in range(repeats):
        agent._last_key = None
        agent.observe(observation)
    elapsed = time.perf_counter() - started
    return {
        "repeats": float(repeats),
        "total_seconds": elapsed,
        "mean_seconds": elapsed / repeats,
    }


def assert_finite_module(module: torch.nn.Module) -> None:
    for parameter in module.parameters():
        if not torch.isfinite(parameter).all():
            raise ValueError("non-finite parameter detected")
