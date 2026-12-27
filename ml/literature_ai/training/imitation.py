from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from literature_ai.contracts.actions import ActionCandidate, enumerate_legal_candidates
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.observation import parse_observation
from literature_ai.data.schema import ImitationExample
from literature_ai.inference.agent import LiteratureAgent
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
    illegal = ~demonstration.mask
    if illegal.any() and torch.any(log_probs.exp()[illegal] > 1e-6):
        raise ContractError("illegal demonstration actions received probability mass")
    return -log_probs[demonstration.selected_index]


def score_demonstration(
    policy: TrainablePolicy,
    example: ImitationExample,
    agents: dict[tuple[str, str], LiteratureAgent],
    device: torch.device,
) -> Demonstration:
    example.validate()
    observation = parse_observation(example.observation)
    seat = observation.player_id
    key = (example.game_id, seat)
    if key not in agents:
        agent = LiteratureAgent.create(seat, example.difficulty, example.observation_index + 17)
        agent.transformer = policy.transformer
        agent.actor = policy.actor
        agent.critic = policy.critic
        agents[key] = agent
    agent = agents[key]
    if agent.difficulty.rating != example.difficulty:
        raise ContractError("demonstration difficulty changed within one seat memory")
    reconstruction = agent.observe(observation)
    legal = enumerate_legal_candidates(observation)
    if [candidate.payload for candidate in legal] != example.candidates:
        raise ContractError("demonstration candidate ordering does not match legal actions")
    candidates = [
        ActionCandidate(kind=str(payload["type"]), payload=payload)
        for payload in example.candidates
    ]
    logits, mask = policy.score_candidates(
        observation,
        reconstruction.observation_repr.to(device),
        reconstruction.card_repr.to(device),
        torch.tensor(reconstruction.beliefs.ownership, dtype=torch.float32, device=device),
        torch.tensor(reconstruction.beliefs.set_beliefs, dtype=torch.float32, device=device),
        torch.tensor(reconstruction.features.values, dtype=torch.float32, device=device),
        example.difficulty / 100.0,
        candidates,
        device,
    )
    return Demonstration(
        logits=logits[0],
        mask=mask[0],
        selected_index=example.selected_index,
        candidate_order=tuple(str(item.get("type")) for item in example.candidates),
        observation=example.observation,
        retained_event_ids=tuple(event.event_id for event in example.history),
        difficulty=example.difficulty,
    )


def train_behavior_cloning(
    policy: TrainablePolicy,
    demonstrations: list[ImitationExample],
    config: TrainingConfig,
    device: torch.device | None = None,
) -> dict[str, Any]:
    if not demonstrations:
        raise ContractError("behavior cloning requires demonstration fixtures")
    if any(not isinstance(item, ImitationExample) for item in demonstrations):
        raise ContractError("imitation training requires demonstration inputs, not cached logits")
    resolved_device = device or torch.device(config.device)
    policy.set_train_mode(config.freeze_belief_encoder)
    parameters = list(policy.actor.parameters())
    if not config.freeze_belief_encoder:
        parameters.extend(policy.transformer.parameters())
    optimizer = build_optimizer(parameters, config)
    losses: list[float] = []
    rng = random.Random(config.seed)
    epochs = max(config.supervised_epochs, 1)
    for _epoch in range(epochs):
        order = list(range(len(demonstrations)))
        rng.shuffle(order)
        agents: dict[tuple[str, str], LiteratureAgent] = {}
        for start in range(0, len(order), config.batch_size):
            batch_indices = order[start : start + config.batch_size]
            batch_losses = []
            for index in batch_indices:
                demonstration = score_demonstration(
                    policy, demonstrations[index], agents, resolved_device
                )
                batch_losses.append(behavior_cloning_loss(demonstration))
            loss = torch.stack(batch_losses).mean()
            if not torch.isfinite(loss):
                raise ContractError("nonfinite imitation loss")
            optimizer.zero_grad()
            loss.backward()
            for parameter in parameters:
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    raise ContractError("nonfinite imitation gradient")
            nn.utils.clip_grad_norm_(parameters, config.grad_clip)
            optimizer.step()
            losses.append(float(loss.detach()))
    return {
        "losses": losses,
        "mean_loss": sum(losses) / len(losses),
        "optimizer": optimizer,
    }


def evaluate_behavior_cloning(
    policy: TrainablePolicy,
    examples: list[ImitationExample],
    device: torch.device,
) -> dict[str, float]:
    policy.set_eval_mode()
    agents: dict[tuple[str, str], LiteratureAgent] = {}
    correct = 0
    total = 0
    losses = []
    with torch.no_grad():
        for example in examples:
            demonstration = score_demonstration(policy, example, agents, device)
            loss = behavior_cloning_loss(demonstration)
            predicted = int(
                torch.argmax(demonstration.logits.masked_fill(~demonstration.mask, -1e9))
            )
            correct += int(predicted == example.selected_index)
            total += 1
            losses.append(float(loss))
    return {
        "accuracy": correct / max(total, 1),
        "nll": sum(losses) / max(len(losses), 1),
        "count": float(total),
    }
