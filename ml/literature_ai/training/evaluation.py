from __future__ import annotations

from typing import Any

from literature_ai.data.dataset import InMemorySupervisedDataset
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training.config import TrainingConfig
from literature_ai.training.supervised import evaluate_supervised


def evaluate_ownership(
    policy: TrainablePolicy,
    dataset: InMemorySupervisedDataset,
    config: TrainingConfig,
    device,
) -> dict[str, float]:
    return evaluate_supervised(policy, dataset, config, device)


def summarize_match_outcomes(results: list[dict[str, Any]]) -> dict[str, float]:
    completed = [item for item in results if item.get("status") == "completed"]
    truncated = [item for item in results if item.get("status") == "truncated"]
    wins = [item for item in completed if item.get("winner") == "A"]
    return {
        "completed": float(len(completed)),
        "truncated": float(len(truncated)),
        "team_a_wins": float(len(wins)),
        "completion_rate": len(completed) / max(len(results), 1),
    }
