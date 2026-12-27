from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from literature_ai.contracts.errors import ContractError
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training.config import TrainingConfig, build_optimizer


@dataclass
class Demonstration:
    logits: torch.Tensor
    mask: torch.Tensor
    selected_index: int
    candidate_order: tuple[str, ...]
    privileged: bool = False
    observation: dict[str, Any] | None = None
    retained_event_ids: tuple[str, ...] = ()
    difficulty: int = 100

    def validate(self) -> None:
        if self.privileged:
            raise ContractError("behavior cloning cannot use privileged demonstration inputs")
        if self.selected_index < 0 or self.selected_index >= self.mask.shape[-1]:
            raise ContractError("selected demonstration action is out of range")
        if not bool(self.mask[self.selected_index]):
            raise ContractError("selected demonstration action is illegal")
        if self.candidate_order and len(self.candidate_order) != int(self.mask.shape[-1]):
            raise ContractError("demonstration candidate ordering does not match the mask")
        if self.observation is not None:
            leaked = {"hands", "trueOwners", "hiddenHands"}.intersection(self.observation)
            if leaked:
                raise ContractError("demonstration observation contains privileged keys")


def behavior_cloning_loss(demonstration: Demonstration) -> torch.Tensor:
    demonstration.validate()
    log_probs = torch.log_softmax(
        demonstration.logits.masked_fill(~demonstration.mask, -1e9), dim=-1
    )
    return -log_probs[demonstration.selected_index]


def train_behavior_cloning(
    policy: TrainablePolicy,
    demonstrations: list[Demonstration],
    config: TrainingConfig,
) -> dict[str, Any]:
    if not demonstrations:
        raise ContractError("behavior cloning requires demonstration fixtures")
    policy.actor.train()
    optimizer = build_optimizer(policy.actor.parameters(), config)
    losses = []
    for demonstration in demonstrations[: config.max_updates * config.batch_size]:
        loss = behavior_cloning_loss(demonstration)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.actor.parameters(), config.grad_clip)
        optimizer.step()
        losses.append(float(loss.detach()))
    return {"losses": losses, "mean_loss": sum(losses) / len(losses), "optimizer": optimizer}
