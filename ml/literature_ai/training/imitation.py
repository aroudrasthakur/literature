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
from literature_ai.data.encoding import (
    EncodedView,
    collate_demonstrations,
    collate_views,
    encode_view,
)
from literature_ai.data.ordering import EpochOrder, batch_count
from literature_ai.data.records import StreamedRecords
from literature_ai.data.schema import ImitationExample
from literature_ai.data.training_view import TrainingViewExample
from literature_ai.inference.reconstruct import parse_retained_input, reconstruct_from_retained
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.reasoning.ownership_projection import project_ownership
from literature_ai.training.config import TrainingConfig, build_optimizer
from literature_ai.training.metrics import ExperimentLogger
from literature_ai.training.precision import Precision, full_precision
from literature_ai.training.profiling import StepObserver
from literature_ai.training.session import TrainingSession, micro_batches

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
        project_ownership(encoded["ownership_logits"], batch["eligible_owners"]),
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


def score_imitation_batch(policy: TrainablePolicy, batch: dict[str, Any]) -> torch.Tensor:
    """Score every candidate of every decision in one pass, as `score_encoded_demonstration`."""
    return score_encoded_batch(policy, encode_imitation_batch(policy, batch), batch)


def encode_imitation_batch(
    policy: TrainablePolicy, batch: dict[str, Any]
) -> dict[str, torch.Tensor]:
    """What the actor takes from the Transformer, with the ownership already projected."""
    lengths = batch["lengths"]
    observations, events = batch["observation_vectors"], batch["event_batch"]
    empty = [row for row, length in enumerate(lengths) if length == 0]
    if empty and len(empty) < len(lengths):
        # An empty history uses its own token, so it is encoded apart from padded ones.
        filled = [row for row, length in enumerate(lengths) if length > 0]
        parts = []
        for rows in (filled, empty):
            index = torch.tensor(rows, device=observations.device)
            chosen = {
                key: value if key == "max_len" else value[index] for key, value in events.items()
            }
            if rows is empty:
                chosen = {key: value[:, :0] for key, value in chosen.items() if key != "max_len"}
                chosen["max_len"] = torch.tensor(0)
            parts.append(policy.transformer(observations[index], chosen))
        order = torch.argsort(torch.tensor(filled + empty)).to(observations.device)
        encoded = {key: torch.cat([part[key] for part in parts])[order] for key in parts[0]}
    else:
        encoded = policy.transformer(observations, events)
    return {
        "observation": encoded["observation"],
        "card_representations": encoded["card_representations"],
        "ownership": project_ownership(encoded["ownership_logits"], batch["eligible_owners"]),
    }


def score_encoded_batch(
    policy: TrainablePolicy, encoded: dict[str, torch.Tensor], batch: dict[str, Any]
) -> torch.Tensor:
    ownership = encoded["ownership"]
    size, device = ownership.shape[0], ownership.device
    return policy.actor(
        encoded["observation"],
        encoded["card_representations"],
        ownership,
        # Training views carry no strategic features, so the actor sees zeros.
        torch.zeros(size, SET_COUNT, 3, device=device),
        torch.zeros(size, PLAYER_COUNT, SET_COUNT, FEATURE_COUNT, device=device),
        batch["phase"],
        batch["scores"],
        batch["difficulty"],
        batch["candidates"],
        batch["candidate_mask"],
    )


def imitation_losses(
    logits: torch.Tensor, mask: torch.Tensor, selected: torch.Tensor
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """The negative log-likelihood of each demonstrated action."""
    masked = full_precision(logits).masked_fill(~mask, -1e9)
    log_probs = torch.log_softmax(masked, dim=-1)
    losses = -log_probs.gather(-1, selected.unsqueeze(-1)).squeeze(-1)
    with torch.no_grad():
        detached = log_probs.detach()
        probabilities = detached.exp()
        predicted = masked.detach().argmax(dim=-1)
        entropy = -(probabilities * detached).masked_fill(~mask, 0.0).sum(dim=-1)
        illegal = probabilities.masked_fill(mask, 0.0).amax()
        legal = mask.gather(-1, predicted.unsqueeze(-1)).squeeze(-1)
    return losses, {
        "correct": (predicted == selected).float(),
        "entropy": entropy,
        "illegal": illegal,
        "legal": legal.float(),
    }


def _encoded_batch(records: list[Any]) -> list[EncodedView] | None:
    """The records as encoded views, when all of them are training views."""
    views: list[EncodedView] = []
    for record in records:
        if isinstance(record, EncodedView):
            views.append(record)
        elif isinstance(record, TrainingViewExample):
            record.validate()
            if not record.metadata["eligibility"]["imitation"]:
                raise ContractError("imitation loss cannot use an ineligible demonstration")
            views.append(encode_view(record, demonstration=True))
        else:
            return None
    return views


def _score_batch(
    policy: TrainablePolicy,
    records: list[Any],
    device: torch.device,
    precision: Precision | None = None,
    pin_memory: bool = True,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], list[str]]:
    """Per-record losses and measurements, batched for training views."""
    views = _encoded_batch(records)
    if views is not None:
        batch = collate_demonstrations(views, device, pin_memory)
        if precision is None:
            logits = score_imitation_batch(policy, batch)
        else:
            with precision.autocast():
                logits = score_imitation_batch(policy, batch)
        losses, measured = imitation_losses(logits, batch["candidate_mask"], batch["selected"])
        return losses, measured, batch["kinds"]
    losses_list, correct, entropy, kinds = [], [], [], []
    for example in records:
        demonstration = score_demonstration(policy, example, device)
        losses_list.append(behavior_cloning_loss(demonstration))
        hit, spread = _accuracy_and_entropy(demonstration)
        correct.append(hit)
        entropy.append(spread)
        kinds.append(demonstration.candidate_order[demonstration.selected_index])
    losses = torch.stack(losses_list)
    return (
        losses,
        {
            "correct": torch.stack(correct),
            "entropy": torch.stack(entropy),
            "illegal": torch.zeros((), device=losses.device),
            "legal": torch.ones_like(losses.detach()),
        },
        kinds,
    )


def _check_illegal(mass: float) -> None:
    if mass > 1e-6:
        raise ContractError("illegal demonstration actions received probability mass")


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
    validation: Records | None = None,
) -> dict[str, Any]:
    """Train the actor. `save` receives the state after epochs, and between steps if asked.

    With `validation`, the actor is measured after epochs and the best weights are kept.
    """
    records = _as_records(demonstrations)
    records.require("train", "imitation")
    if validation is not None:
        validation.require("validation", "imitation")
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
    window = config.batch_size * config.production.gradient_accumulation
    steps_per_epoch = batch_count(len(records), window)
    observer = StepObserver(
        logger,
        resolved_device,
        start_step=start_epoch * steps_per_epoch + skip,
        total_steps=epochs * steps_per_epoch,
    )
    session = TrainingSession(
        config,
        resolved_device,
        optimizer,
        config.actor_lr(),
        epochs * steps_per_epoch,
        resumed.get("session"),
    )
    selection = dict(resumed.get("selection") or {})
    if validation is not None and not selection:
        selection = {
            "best": math.inf,
            "stale": 0,
            "history": [],
            "best_state": _policy_state(policy),
        }
    if selection:
        selection["history"] = list(selection["history"])

    def state(epoch: int, minibatch: int) -> dict[str, Any]:
        current = {
            "losses": losses,
            "mean_loss": sum(losses) / max(len(losses), 1),
            "optimizer": optimizer,
            "epoch": epoch,
            "minibatch": minibatch,
            "epoch_totals": (loss_sum, trained),
            "global_step": observer.step,
            "last_epoch_loss": last_epoch_loss,
        }
        extra = session.state()
        if extra:
            current["session"] = extra
        if selection:
            current["selection"] = selection
        return current

    def stopped() -> bool:
        return bool(selection) and selection["stale"] >= config.early_stopping_patience

    def store(epoch: int, minibatch: int) -> None:
        if save is not None:
            save(state(epoch, minibatch))
            session.saved(observer.step)

    def validate(epoch: int, train_loss: float) -> None:
        assert validation is not None
        started = time.perf_counter()
        measured = evaluate_behavior_cloning(policy, validation, resolved_device, config)
        if not math.isfinite(measured["nll"]):
            raise ContractError("nonfinite imitation validation loss")
        score = (
            -measured["accuracy"]
            if config.production.selection_metric == "accuracy"
            else measured["nll"]
        )
        if session.improved(score, selection["best"]):
            selection["best"] = score
            selection["stale"] = 0
            selection["best_state"] = _policy_state(policy)
            selection["best_metrics"] = measured
        else:
            selection["stale"] += 1
        selection["history"].append({"epoch": epoch, "train_loss": train_loss, **measured})
        if logger is not None:
            logger.emit(
                "validation",
                {
                    **imitation_metrics(measured, train_loss, len(validation.game_ids())),
                    "validation/early_stopping_stale": selection["stale"],
                    "validation/early_stopped": stopped(),
                    "performance/validation_seconds": time.perf_counter() - started,
                },
                step=observer.step,
                epoch=epoch,
            )
        policy.set_train_mode(config.freeze_belief_encoder)

    saved_at: tuple[int, int] | None = None
    epoch, minibatch = start_epoch, skip

    def current() -> dict[str, Any]:
        return state(epoch, minibatch)

    with session.guarded(save):
        while epoch < epochs and not stopped():
            session.stop_reason = session.budget(observer.step)
            if session.stop_reason is not None:
                break
            epoch_started = time.perf_counter()
            observer.restart_clock()
            order = EpochOrder(config.seed, epoch, config.shuffle_buffer)
            batches = records.batches(window, order, skip)
            minibatch = skip
            session.mark(current)
            while True:
                with observer.phase("data"):
                    batch = next(batches, None)
                if batch is None:
                    break
                loss, metrics = _train_step(
                    policy, parameters, session, batch, config, resolved_device, observer
                )
                losses.append(loss)
                loss_sum += loss * len(batch)
                trained += len(batch)
                minibatch += 1
                metrics.update(session.progress(len(records), minibatch, steps_per_epoch))
                observer.end_step(metrics, samples=len(batch), epoch=epoch)
                session.mark(current)
                if minibatch >= steps_per_epoch:
                    continue
                if validation is not None and session.validates_step(observer.step):
                    observer.flush(epoch)
                    validate(epoch, loss_sum / trained)
                    observer.restart_clock()
                    if stopped():
                        break
                session.stop_reason = session.budget(observer.step)
                if session.stop_reason is not None:
                    break
                if save is not None and session.checkpoint_due(observer.step):
                    store(epoch, minibatch)
            observer.flush(epoch)
            if session.stop_reason is not None or stopped():
                break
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
            if validation is not None and session.validates_epoch(epoch, epochs):
                validate(epoch, last_epoch_loss)
            loss_sum, trained, skip = 0.0, 0, 0
            epoch += 1
            minibatch = 0
            if save is not None and epoch % config.checkpoint_frequency == 0:
                store(epoch, 0)
                saved_at = (epoch, 0)
        end = (epoch, minibatch)
        if save is not None and saved_at != end:
            store(*end)
    result = state(*end)
    if session.stop_reason is not None:
        result["stop_reason"] = session.stop_reason
    return result


def _policy_state(policy: TrainablePolicy) -> dict[str, dict[str, torch.Tensor]]:
    return {
        name: {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}
        for name, module in (("actor", policy.actor), ("transformer", policy.transformer))
    }


def load_policy_state(policy: TrainablePolicy, state: dict[str, dict[str, torch.Tensor]]) -> None:
    policy.actor.load_state_dict(state["actor"])
    policy.transformer.load_state_dict(state["transformer"])


def _train_step(
    policy: TrainablePolicy,
    parameters: list[nn.Parameter],
    session: TrainingSession,
    batch: list[Any],
    config: TrainingConfig,
    device: torch.device,
    observer: StepObserver,
) -> tuple[float, dict[str, Any]]:
    parts = (
        micro_batches(batch, config.batch_size, config.production)
        if config.production.accumulates
        else [batch]
    )
    session.prepare_update(observer.step)
    total = torch.zeros((), dtype=torch.float64, device=device)
    correct = torch.zeros((), device=device)
    entropy = torch.zeros((), device=device)
    illegal = torch.zeros((), device=device)
    for part in parts:
        with observer.phase("forward", on_device=True):
            losses, measured, _kinds = _score_batch(
                policy, part, device, session.precision, config.pin_memory
            )
        share = losses.sum() / len(batch)
        total += losses.detach().double().sum()
        correct += measured["correct"].sum()
        entropy += measured["entropy"].sum()
        illegal = torch.maximum(illegal, measured["illegal"])
        with observer.phase("backward", on_device=True):
            session.precision.backward(share)
    loss_total, mass = torch.stack([total, illegal.double()]).tolist()
    _check_illegal(mass)
    loss_value = loss_total / len(batch)
    with observer.phase("optimizer", on_device=True):
        norm = session.apply_update(parameters, loss_value, "imitation")
    metrics: dict[str, Any] = {
        "train/loss": loss_value,
        "train/grad_norm": norm,
        "train/learning_rate": float(session.optimizer.param_groups[0]["lr"]),
        **session.update_metrics(batch, parts),
    }
    if observer.logger is not None:
        metrics["imitation/train_accuracy"] = correct / len(batch)
        metrics["imitation/train_entropy"] = entropy / len(batch)
    return loss_value, metrics


def imitation_metrics(measured: dict[str, Any], train_loss: float, games: int) -> dict[str, float]:
    metrics = {
        "validation/loss": measured["nll"],
        "validation/loss_gap": measured["nll"] - train_loss,
        "validation/records": measured["count"],
        "validation/games": games,
        "imitation/action_accuracy": measured["accuracy"],
        "imitation/policy_entropy": measured["policy_entropy"],
        **{
            f"imitation/by_action/{kind}/{name}": value
            for kind, row in measured["by_action_type"].items()
            for name, value in row.items()
        },
    }
    if "legal_action_compliance" in measured:
        metrics["imitation/legal_action_compliance"] = measured["legal_action_compliance"]
    return metrics


def evaluate_behavior_cloning(
    policy: TrainablePolicy,
    examples: Records | list[ImitationExample] | list[TrainingViewExample],
    device: torch.device,
    config: TrainingConfig | None = None,
) -> dict[str, Any]:
    """Measure the actor. With `config`, the report also holds per-action loss and compliance."""
    before_actor = [parameter.detach().cpu().clone() for parameter in policy.actor.parameters()]
    before_encoder = [
        parameter.detach().cpu().clone() for parameter in policy.transformer.parameters()
    ]
    policy.set_eval_mode()
    records = examples if isinstance(examples, Records) else ListRecords(examples)
    settings = config.production if config is not None else None
    precision = Precision(settings.precision if settings else "fp32", device)
    size = (settings.validation_batch_size if settings else None) or EVALUATION_BATCH
    # Demonstrations, correct predictions, loss and entropy of each action type.
    sums: dict[str, list[float]] = {}
    legal = 0.0
    with torch.no_grad():
        for group in records.batches(size):
            parts = (
                micro_batches(group, size, settings)
                if settings is not None and settings.max_batch_events is not None
                else [group]
            )
            for batch in parts:
                losses, measured, kinds = _score_batch(policy, batch, device, precision)
                rows = torch.stack(
                    [measured["correct"], losses, measured["entropy"], measured["legal"]], dim=1
                ).tolist()
                _check_illegal(float(measured["illegal"]))
                for kind, (hit, loss, spread, allowed) in zip(kinds, rows, strict=True):
                    previous = sums.get(kind, [0.0] * 4)
                    sums[kind] = [
                        old + new
                        for old, new in zip(previous, [1.0, hit, loss, spread], strict=True)
                    ]
                    legal += allowed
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
    by_action = {
        kind: {"accuracy": row[1] / row[0], "count": row[0]} for kind, row in sorted(sums.items())
    }
    result: dict[str, Any] = {
        "accuracy": correct / max(total, 1),
        "nll": loss_sum / max(total, 1),
        "count": float(total),
        "policy_entropy": entropy_sum / max(total, 1),
        "by_action_type": by_action,
    }
    if config is not None:
        for kind, row in by_action.items():
            row["nll"] = sums[kind][2] / sums[kind][0]
        result["legal_action_compliance"] = legal / max(total, 1)
    return result
