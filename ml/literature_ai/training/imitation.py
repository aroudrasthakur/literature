from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable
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
from literature_ai.data.dataset import ListRecords
from literature_ai.data.encoding import EncodedView, collate_views, encode_view
from literature_ai.data.ordering import EpochOrder, batch_count
from literature_ai.data.records import StreamedRecords
from literature_ai.data.schema import ImitationExample
from literature_ai.data.training_view import TrainingViewExample
from literature_ai.inference.reconstruct import parse_retained_input, reconstruct_from_retained
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training.config import TrainingConfig, build_optimizer
from literature_ai.training.metrics import ExperimentLogger
from literature_ai.training.profiling import StepObserver

Records = ListRecords | StreamedRecords
EVALUATION_BATCH = 64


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
    example: ImitationExample | TrainingViewExample | EncodedView,
    device: torch.device,
) -> Demonstration:
    if isinstance(example, EncodedView):
        return score_encoded_demonstration(policy, example, device)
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
    encoded = encode_view(example, demonstration=True)
    demonstration = score_encoded_demonstration(policy, encoded, device)
    demonstration.observation = example.input
    return demonstration


def score_encoded_demonstration(
    policy: TrainablePolicy, example: EncodedView, device: torch.device
) -> Demonstration:
    decision = example.demonstration
    if decision is None:
        raise ContractError("imitation requires records that were encoded with their actions")
    batch = collate_views([example], device)
    encoded = policy.transformer(batch["observation_vectors"], batch["event_batch"])
    phase = torch.zeros(1, len(PHASES), dtype=torch.float32)
    phase[0, decision.phase] = 1.0
    mask = torch.ones(1, len(decision.kinds), dtype=torch.bool, device=device)
    logits = policy.actor(
        encoded["observation"],
        encoded["card_representations"],
        torch.softmax(encoded["ownership_logits"], dim=-1),
        # Training views carry no strategic features, so the actor sees zeros.
        torch.zeros(1, SET_COUNT, 3, device=device),
        torch.zeros(1, PLAYER_COUNT, SET_COUNT, FEATURE_COUNT, device=device),
        phase.to(device),
        torch.tensor([decision.scores], dtype=torch.float32, device=device),
        torch.tensor([[example.difficulty / 100.0]], dtype=torch.float32, device=device),
        torch.from_numpy(decision.candidates).unsqueeze(0).to(device),
        mask,
    )
    return Demonstration(
        logits=logits[0],
        mask=mask[0],
        selected_index=decision.selected,
        candidate_order=decision.kinds,
        difficulty=example.difficulty,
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


def _as_records(
    demonstrations: Records | list[ImitationExample] | list[TrainingViewExample],
) -> Records:
    if not len(demonstrations):
        raise ContractError("behavior cloning requires demonstration fixtures")
    if isinstance(demonstrations, StreamedRecords):
        return demonstrations
    if any(
        not isinstance(item, (ImitationExample, TrainingViewExample)) for item in demonstrations
    ):
        raise ContractError("imitation training requires demonstration inputs, not cached logits")
    return (
        demonstrations if isinstance(demonstrations, ListRecords) else ListRecords(demonstrations)
    )


def train_behavior_cloning(
    policy: TrainablePolicy,
    demonstrations: Records | list[ImitationExample] | list[TrainingViewExample],
    config: TrainingConfig,
    device: torch.device | None = None,
    resume_state: dict[str, Any] | None = None,
    logger: ExperimentLogger | None = None,
    save: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Train the actor. `save` receives the state after epochs, and between steps if asked."""
    records = _as_records(demonstrations)
    records.require("train", "imitation")
    resolved_device = device or torch.device(config.device)
    policy.set_train_mode(config.freeze_belief_encoder)
    parameters = list(policy.actor.parameters())
    if not config.freeze_belief_encoder:
        parameters.extend(policy.transformer.parameters())
    optimizer = build_optimizer(parameters, config, learning_rate=config.actor_lr())
    resumed = resume_state or {}
    if "imitationOptimizer" in resumed:
        optimizer.load_state_dict(resumed["imitationOptimizer"])
    start_epoch = int(resumed.get("epoch", 0))
    skip = int(resumed.get("minibatch", 0))
    losses: list[float] = list(resumed.get("losses", []))
    loss_sum, trained = resumed.get("epoch_totals") or (0.0, 0)
    last_epoch_loss = float(resumed.get("last_epoch_loss", math.nan))
    epochs = max(config.supervised_epochs, 1)
    steps_per_epoch = batch_count(len(records), config.batch_size)
    observer = StepObserver(
        logger,
        resolved_device,
        start_step=start_epoch * steps_per_epoch + skip,
        total_steps=epochs * steps_per_epoch,
    )

    def state(epoch: int, minibatch: int) -> dict[str, Any]:
        return {
            "losses": losses,
            "mean_loss": sum(losses) / max(len(losses), 1),
            "optimizer": optimizer,
            "epoch": epoch,
            "minibatch": minibatch,
            "epoch_totals": (loss_sum, trained),
            "global_step": observer.step,
            "last_epoch_loss": last_epoch_loss,
        }

    saved_at: tuple[int, int] | None = None
    for epoch in range(start_epoch, epochs):
        epoch_started = time.perf_counter()
        observer.restart_clock()
        order = EpochOrder(config.seed, epoch, config.shuffle_buffer)
        batches = records.batches(config.batch_size, order, skip)
        minibatch = skip
        while True:
            with observer.phase("data"):
                batch = next(batches, None)
            if batch is None:
                break
            loss, metrics = _train_step(
                policy, parameters, optimizer, batch, config, resolved_device, observer
            )
            losses.append(loss)
            loss_sum += loss * len(batch)
            trained += len(batch)
            minibatch += 1
            observer.end_step(metrics, samples=len(batch), epoch=epoch)
            if (
                save is not None
                and config.checkpoint_every_steps is not None
                and observer.step % config.checkpoint_every_steps == 0
                and minibatch < steps_per_epoch
            ):
                save(state(epoch, minibatch))
        observer.flush(epoch)
        # Weighted by demonstrations, like the validation loss it is compared with.
        last_epoch_loss = loss_sum / trained
        if logger is not None:
            logger.emit(
                "epoch",
                {
                    "train/epoch_loss": last_epoch_loss,
                    "performance/epoch_seconds": time.perf_counter() - epoch_started,
                },
                step=observer.step,
                epoch=epoch,
            )
        loss_sum, trained, skip = 0.0, 0, 0
        if save is not None and (epoch + 1) % config.checkpoint_frequency == 0:
            save(state(epoch + 1, 0))
            saved_at = (epoch + 1, 0)
    end = (max(start_epoch, epochs), 0)
    if save is not None and saved_at != end:
        save(state(*end))
    return state(*end)


def _train_step(
    policy: TrainablePolicy,
    parameters: list[nn.Parameter],
    optimizer: torch.optim.Optimizer,
    batch: list[Any],
    config: TrainingConfig,
    device: torch.device,
    observer: StepObserver,
) -> tuple[float, dict[str, Any]]:
    batch_losses = []
    batch_scores = []
    with observer.phase("forward"):
        for example in batch:
            demonstration = score_demonstration(policy, example, device)
            batch_losses.append(behavior_cloning_loss(demonstration))
            if observer.logger is not None:
                batch_scores.append(_accuracy_and_entropy(demonstration))
    loss = torch.stack(batch_losses).mean()
    optimizer.zero_grad()
    with observer.phase("backward", on_device=True):
        loss.backward()
    grad_norm = nn.utils.clip_grad_norm_(parameters, config.grad_clip)
    loss_value, norm = torch.stack([loss.detach(), grad_norm]).tolist()
    if not math.isfinite(loss_value):
        raise ContractError("nonfinite imitation loss")
    if not math.isfinite(norm):
        raise ContractError("nonfinite imitation gradient")
    with observer.phase("optimizer", on_device=True):
        optimizer.step()
    metrics: dict[str, Any] = {
        "train/loss": loss_value,
        "train/grad_norm": norm,
        "train/learning_rate": float(optimizer.param_groups[0]["lr"]),
    }
    if batch_scores:
        correct, entropy = zip(*batch_scores, strict=True)
        metrics["imitation/train_accuracy"] = torch.stack(correct).mean()
        metrics["imitation/train_entropy"] = torch.stack(entropy).mean()
    return loss_value, metrics


def evaluate_behavior_cloning(
    policy: TrainablePolicy,
    examples: Records | list[ImitationExample] | list[TrainingViewExample],
    device: torch.device,
) -> dict[str, Any]:
    before_actor = [parameter.detach().cpu().clone() for parameter in policy.actor.parameters()]
    before_encoder = [
        parameter.detach().cpu().clone() for parameter in policy.transformer.parameters()
    ]
    policy.set_eval_mode()
    records = examples if isinstance(examples, Records) else ListRecords(examples)
    # Demonstrations, correct predictions, loss and entropy of each action type.
    sums: dict[str, list[float]] = {}
    with torch.no_grad():
        for batch in records.batches(EVALUATION_BATCH):
            kinds = []
            results = []
            for example in batch:
                demonstration = score_demonstration(policy, example, device)
                hit, entropy = _accuracy_and_entropy(demonstration)
                kinds.append(demonstration.candidate_order[demonstration.selected_index])
                results.append(torch.stack([hit, behavior_cloning_loss(demonstration), entropy]))
            for kind, row in zip(kinds, torch.stack(results).tolist(), strict=True):
                previous = sums.get(kind, [0.0] * 4)
                sums[kind] = [old + new for old, new in zip(previous, [1.0, *row], strict=True)]
    total, correct, loss_sum, entropy_sum = (
        [sum(column) for column in zip(*sums.values(), strict=True)] if sums else [0.0] * 4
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
        "nll": loss_sum / max(total, 1),
        "count": float(total),
        "policy_entropy": entropy_sum / max(total, 1),
        "by_action_type": {
            kind: {"accuracy": row[1] / row[0], "count": row[0]}
            for kind, row in sorted(sums.items())
        },
    }
