from __future__ import annotations

import hashlib
import math
import random
import time
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from literature_ai.contracts.actions import ActionCandidate, enumerate_legal_candidates
from literature_ai.contracts.catalog import SET_COUNT
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.observation import PHASES
from literature_ai.contracts.outputs import FEATURE_COUNT
from literature_ai.contracts.seats import PLAYER_COUNT
from literature_ai.data.dataset import require_records
from literature_ai.data.schema import ImitationExample
from literature_ai.data.training_view import (
    TrainingViewExample,
    enumerate_ego_candidates,
    selected_ego_index,
)
from literature_ai.inference.reconstruct import parse_retained_input, reconstruct_from_retained
from literature_ai.models.actor import encode_candidate
from literature_ai.models.embeddings import (
    PHASE_INDEX,
    batch_event_tensors,
    encode_actor_input_vector,
)
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training.config import TrainingConfig, build_optimizer
from literature_ai.training.metrics import ExperimentLogger
from literature_ai.training.profiling import StepObserver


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
    features: torch.Tensor | None = None
    ownership: torch.Tensor | None = None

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


def _accuracy_and_entropy(demonstration: Demonstration) -> tuple[torch.Tensor, torch.Tensor]:
    """Both stay on the device, so that training does not wait for them."""
    logits = demonstration.logits.detach().masked_fill(~demonstration.mask, -1e9)
    log_probs = torch.log_softmax(logits, dim=-1)
    correct = (torch.argmax(logits) == demonstration.selected_index).float()
    return correct, -(log_probs.exp() * log_probs).sum()


def reconstruct_demonstration_inputs(example: ImitationExample):
    example.validate()
    return parse_retained_input(
        example.observation,
        example.history,
        example.difficulty,
        forgotten_request=example.forgotten_request,
        now_ms=example.now_ms,
        sample_seed=_demonstration_seed(example),
        observation_index=example.observation_index,
    )


def _demonstration_seed(example: ImitationExample) -> int:
    if example.sample_seed is not None:
        return int(example.sample_seed)
    material = (
        f"{example.game_id}:{example.seat_id}:{example.observation_index}:{example.difficulty}"
    )
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def score_demonstration(
    policy: TrainablePolicy,
    example: ImitationExample | TrainingViewExample,
    device: torch.device,
) -> Demonstration:
    if isinstance(example, TrainingViewExample):
        return score_training_view_demonstration(policy, example, device)
    return score_observation_demonstration(policy, example, device)


def score_training_view_demonstration(
    policy: TrainablePolicy,
    example: TrainingViewExample,
    device: torch.device,
) -> Demonstration:
    example.validate()
    if not example.metadata["eligibility"]["imitation"]:
        raise ContractError("imitation loss cannot use an ineligible demonstration")
    candidates = enumerate_ego_candidates(example.input["legalActions"])
    selected = selected_ego_index(example)
    vector = encode_actor_input_vector(example.input, example.difficulty / 100.0)
    event_batch = batch_event_tensors([example.history], [len(example.history)])
    event_batch = {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in event_batch.items()
    }
    encoded = policy.transformer(
        torch.tensor(vector, dtype=torch.float32, device=device).unsqueeze(0),
        event_batch,
    )
    ownership = torch.softmax(encoded["ownership_logits"], dim=-1)
    set_beliefs = torch.zeros(1, SET_COUNT, 3, dtype=torch.float32, device=device)
    features = torch.zeros(
        1, PLAYER_COUNT, SET_COUNT, FEATURE_COUNT, dtype=torch.float32, device=device
    )
    phase = torch.zeros(1, len(PHASES), dtype=torch.float32, device=device)
    phase[0, PHASE_INDEX[example.input["table"]["phase"]["kind"]]] = 1.0
    scores = torch.tensor(
        [
            [
                example.input["table"]["scores"]["own"] / 5.0,
                example.input["table"]["scores"]["opponent"] / 5.0,
            ]
        ],
        dtype=torch.float32,
        device=device,
    )
    candidate_repr = torch.zeros(
        1,
        len(candidates),
        encode_candidate(candidates[0], features[0].detach().cpu(), scores[0].detach().cpu()).shape[
            -1
        ],
        dtype=torch.float32,
        device=device,
    )
    mask = torch.ones(1, len(candidates), dtype=torch.bool, device=device)
    for column, candidate in enumerate(candidates):
        candidate_repr[0, column] = encode_candidate(
            candidate, features[0].detach().cpu(), scores[0].detach().cpu()
        ).to(device)
    logits = policy.actor(
        encoded["observation"],
        encoded["card_representations"],
        ownership,
        set_beliefs,
        features,
        phase,
        scores,
        torch.tensor([example.difficulty / 100.0], dtype=torch.float32, device=device).unsqueeze(
            -1
        ),
        candidate_repr,
        mask,
    )
    return Demonstration(
        logits=logits[0],
        mask=mask[0],
        selected_index=selected,
        candidate_order=tuple(candidate.kind for candidate in candidates),
        observation=example.input,
        difficulty=example.difficulty,
        features=features[0].detach().cpu(),
        ownership=ownership[0].detach().cpu(),
    )


def score_observation_demonstration(
    policy: TrainablePolicy,
    example: ImitationExample,
    device: torch.device,
) -> Demonstration:
    snapshot = reconstruct_demonstration_inputs(example)
    reconstruction = reconstruct_from_retained(policy, snapshot, device)
    legal = enumerate_legal_candidates(snapshot.observation)
    if [candidate.payload for candidate in legal] != example.candidates:
        raise ContractError("demonstration candidate ordering does not match legal actions")
    candidates = [
        ActionCandidate(kind=str(payload["type"]), payload=payload)
        for payload in example.candidates
    ]
    logits, mask = policy.score_candidates(
        snapshot.observation,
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
        retained_event_ids=reconstruction.retained_event_ids,
        difficulty=example.difficulty,
        features=torch.tensor(reconstruction.features.values, dtype=torch.float32),
        ownership=torch.tensor(reconstruction.beliefs.ownership, dtype=torch.float32),
    )


def train_behavior_cloning(
    policy: TrainablePolicy,
    demonstrations: list[ImitationExample] | list[TrainingViewExample],
    config: TrainingConfig,
    device: torch.device | None = None,
    resume_state: dict[str, Any] | None = None,
    logger: ExperimentLogger | None = None,
) -> dict[str, Any]:
    if not demonstrations:
        raise ContractError("behavior cloning requires demonstration fixtures")
    if any(
        not isinstance(item, (ImitationExample, TrainingViewExample)) for item in demonstrations
    ):
        raise ContractError("imitation training requires demonstration inputs, not cached logits")
    require_records(demonstrations, "train", "imitation")
    resolved_device = device or torch.device(config.device)
    policy.set_train_mode(config.freeze_belief_encoder)
    parameters = list(policy.actor.parameters())
    if not config.freeze_belief_encoder:
        parameters.extend(policy.transformer.parameters())
    optimizer = build_optimizer(parameters, config, learning_rate=config.actor_lr())
    start_epoch = 0
    start_batch = 0
    losses: list[float] = []
    if resume_state:
        if "imitationOptimizer" in resume_state:
            optimizer.load_state_dict(resume_state["imitationOptimizer"])
        start_epoch = int(resume_state.get("epoch", 0))
        start_batch = int(resume_state.get("minibatch", 0))
        losses = list(resume_state.get("losses", []))
    rng = random.Random(config.seed)
    if resume_state and "shuffleRng" in resume_state:
        rng.setstate(resume_state["shuffleRng"])
    else:
        for _epoch in range(start_epoch):
            warmup = list(range(len(demonstrations)))
            rng.shuffle(warmup)
    epochs = max(config.supervised_epochs, 1)
    completed_epoch = start_epoch
    completed_batch = start_batch
    last_epoch_loss = math.nan
    steps_per_epoch = math.ceil(len(demonstrations) / config.batch_size)
    observer = StepObserver(
        logger,
        resolved_device,
        start_step=start_epoch * steps_per_epoch + start_batch,
        total_steps=epochs * steps_per_epoch,
    )
    for epoch in range(start_epoch, epochs):
        order = list(range(len(demonstrations)))
        rng.shuffle(order)
        batch_starts = list(range(0, len(order), config.batch_size))
        first_batch = start_batch if epoch == start_epoch else 0
        epoch_started = time.perf_counter()
        loss_sum = 0.0
        trained = 0
        observer.restart_clock()
        for batch_number, start in enumerate(batch_starts):
            if batch_number < first_batch:
                continue
            batch_indices = order[start : start + config.batch_size]
            batch_losses = []
            batch_scores = []
            with observer.phase("forward"):
                for index in batch_indices:
                    demonstration = score_demonstration(
                        policy, demonstrations[index], resolved_device
                    )
                    batch_losses.append(behavior_cloning_loss(demonstration))
                    if logger is not None:
                        batch_scores.append(_accuracy_and_entropy(demonstration))
            loss = torch.stack(batch_losses).mean()
            if not torch.isfinite(loss):
                raise ContractError("nonfinite imitation loss")
            optimizer.zero_grad()
            with observer.phase("backward", on_device=True):
                loss.backward()
            for parameter in parameters:
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    raise ContractError("nonfinite imitation gradient")
            grad_norm = nn.utils.clip_grad_norm_(parameters, config.grad_clip)
            with observer.phase("optimizer", on_device=True):
                optimizer.step()
            losses.append(float(loss.detach()))
            loss_sum += losses[-1] * len(batch_indices)
            trained += len(batch_indices)
            observer.end_step(
                {
                    "train/loss": losses[-1],
                    "train/grad_norm": grad_norm,
                    "train/learning_rate": float(optimizer.param_groups[0]["lr"]),
                    **(
                        {
                            "imitation/train_accuracy": torch.stack(
                                [correct for correct, _entropy in batch_scores]
                            ).mean(),
                            "imitation/train_entropy": torch.stack(
                                [entropy for _correct, entropy in batch_scores]
                            ).mean(),
                        }
                        if batch_scores
                        else {}
                    ),
                },
                samples=len(batch_indices),
                epoch=epoch,
            )
            completed_epoch = epoch
            completed_batch = batch_number + 1
        observer.flush(epoch)
        if trained:
            # Weighted by demonstrations, like the validation loss it is compared with.
            last_epoch_loss = loss_sum / trained
        if logger is not None and trained:
            logger.emit(
                "epoch",
                {
                    "train/epoch_loss": last_epoch_loss,
                    "performance/epoch_seconds": time.perf_counter() - epoch_started,
                },
                step=observer.step,
                epoch=epoch,
            )
        start_batch = 0
        completed_epoch = epoch + 1
        completed_batch = 0
    return {
        "losses": losses,
        "mean_loss": sum(losses) / max(len(losses), 1),
        "optimizer": optimizer,
        "epoch": completed_epoch,
        "minibatch": completed_batch,
        "shuffleRng": rng.getstate(),
        "global_step": observer.step,
        "last_epoch_loss": last_epoch_loss,
    }


def evaluate_behavior_cloning(
    policy: TrainablePolicy,
    examples: list[ImitationExample] | list[TrainingViewExample],
    device: torch.device,
) -> dict[str, Any]:
    before_actor = [parameter.detach().cpu().clone() for parameter in policy.actor.parameters()]
    before_encoder = [
        parameter.detach().cpu().clone() for parameter in policy.transformer.parameters()
    ]
    policy.set_eval_mode()
    correct = 0
    total = 0
    losses = []
    entropy_sum = 0.0
    by_action: dict[str, list[int]] = {}
    with torch.no_grad():
        for example in examples:
            demonstration = score_demonstration(policy, example, device)
            loss = behavior_cloning_loss(demonstration)
            predicted = int(
                torch.argmax(demonstration.logits.masked_fill(~demonstration.mask, -1e9))
            )
            selected = (
                selected_ego_index(example)
                if isinstance(example, TrainingViewExample)
                else example.selected_index
            )
            correct += int(predicted == selected)
            total += 1
            losses.append(float(loss))
            entropy_sum += float(_accuracy_and_entropy(demonstration)[1])
            by_action.setdefault(demonstration.candidate_order[selected], []).append(
                int(predicted == selected)
            )
    after_actor = list(policy.actor.parameters())
    after_encoder = list(policy.transformer.parameters())
    if any(
        not torch.equal(left, right.detach().cpu())
        for left, right in zip(before_actor, after_actor, strict=True)
    ) or any(
        not torch.equal(left, right.detach().cpu())
        for left, right in zip(before_encoder, after_encoder, strict=True)
    ):
        raise ContractError("imitation validation updated model parameters")
    return {
        "accuracy": correct / max(total, 1),
        "nll": sum(losses) / max(len(losses), 1),
        "count": float(total),
        "policy_entropy": entropy_sum / max(total, 1),
        "by_action_type": {
            kind: {"accuracy": sum(hits) / len(hits), "count": float(len(hits))}
            for kind, hits in sorted(by_action.items())
        },
    }
