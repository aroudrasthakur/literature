from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
from torch import nn

from literature_ai.contracts.errors import ContractError
from literature_ai.data.collate import collate_supervised
from literature_ai.data.dataset import InMemorySupervisedDataset, require_records
from literature_ai.data.schema import SupervisedExample
from literature_ai.data.training_view import TrainingViewExample, eligible_owners
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.reasoning.constraints import CONFIRMED, IMPOSSIBLE
from literature_ai.training.config import TrainingConfig, build_optimizer
from literature_ai.training.metrics import ExperimentLogger
from literature_ai.training.profiling import StepObserver

# First history length of each reported group.
HISTORY_BUCKETS = (0, 32, 64, 128, 256)


def history_bucket(length: int) -> str:
    index = max(place for place, start in enumerate(HISTORY_BUCKETS) if length >= start)
    if index + 1 == len(HISTORY_BUCKETS):
        return f"{HISTORY_BUCKETS[index]:03d}-up"
    return f"{HISTORY_BUCKETS[index]:03d}-{HISTORY_BUCKETS[index + 1] - 1:03d}"


def expected_calibration_error(
    confidences: list[float],
    corrects: list[float],
    bins: int = 10,
) -> float:
    """Top-label calibration error over equal-width bins, weighted by cards."""
    if not confidences:
        return 0.0
    total = len(confidences)
    error = 0.0
    for index in range(bins):
        lower = index / bins
        upper = (index + 1) / bins
        members = [
            item
            for item, confidence in enumerate(confidences)
            if (confidence > lower or index == 0)
            # A rounded probability can land just above 1.
            and (confidence <= upper or index == bins - 1)
        ]
        if not members:
            continue
        accuracy = sum(corrects[item] for item in members) / len(members)
        mean_confidence = sum(confidences[item] for item in members) / len(members)
        error += (len(members) / total) * abs(accuracy - mean_confidence)
    return error


def _constraint_violations(
    logits: torch.Tensor, scored: torch.Tensor, eligible: torch.Tensor
) -> tuple[float, float]:
    """Compare the raw prediction for each scored card with the eligible owners.

    Returns how many cards have an ineligible seat as the most likely owner, and
    the summed probability on ineligible seats. No mask is applied first, because
    a masked prediction could never violate anything.
    """
    probabilities = torch.softmax(logits.detach()[scored], dim=-1)
    allowed = eligible[scored]
    top = probabilities.argmax(dim=-1, keepdim=True)
    violations = (~allowed.gather(-1, top)).sum()
    mass = (probabilities * ~allowed).sum()
    return float(violations), float(mass)


def masked_ownership_loss(
    logits: torch.Tensor,
    true_owners: torch.Tensor,
    unresolved_mask: torch.Tensor,
    unknown_owner_mask: torch.Tensor,
    constraints: torch.Tensor,
    eligible: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Mean negative log-likelihood per unknown, unresolved card of the batch.

    `constraints` mask the prediction. `eligible` only measures it, and defaults
    to the seats that the constraints allow.
    """
    batch, cards, _seats = logits.shape
    losses = []
    unknown_correct = 0
    unknown_total = 0
    known_correct = 0
    known_total = 0
    nll_values = []
    brier_values = []
    confidences: list[float] = []
    corrects: list[int] = []
    per_example: list[tuple[int, int, float]] = []
    for batch_index in range(batch):
        first_value, first_correct = len(nll_values), unknown_correct
        for card in range(cards):
            if not bool(unresolved_mask[batch_index, card]):
                continue
            owner = int(true_owners[batch_index, card])
            if owner < 0:
                continue
            if int(constraints[batch_index, card, owner]) == IMPOSSIBLE:
                raise ContractError(
                    "sound constraint excluded the true owner; data or reasoning error"
                )
            row = logits[batch_index, card]
            impossible = constraints[batch_index, card] == IMPOSSIBLE
            masked = row.masked_fill(impossible, -1e9)
            log_probs = torch.log_softmax(masked, dim=-1)
            nll = -log_probs[owner]
            probs = log_probs.exp()
            target = torch.zeros_like(probs)
            target[owner] = 1.0
            brier = torch.sum((probs - target) ** 2)
            predicted = int(torch.argmax(masked))
            if bool(unknown_owner_mask[batch_index, card]):
                losses.append(nll)
                nll_values.append(float(nll.detach()))
                brier_values.append(float(brier.detach()))
                unknown_total += 1
                unknown_correct += int(predicted == owner)
                confidences.append(float(probs[predicted].detach()))
                corrects.append(int(predicted == owner))
            else:
                known_total += 1
                known_correct += int(predicted == owner)
        values = nll_values[first_value:]
        per_example.append((len(values), unknown_correct - first_correct, sum(values)))
    if not losses:
        raise ContractError("supervised batch has no unknown unresolved labels")
    loss = torch.stack(losses).mean()
    violations, ineligible_mass = _constraint_violations(
        logits,
        unresolved_mask & unknown_owner_mask & (true_owners >= 0),
        constraints != IMPOSSIBLE if eligible is None else eligible,
    )
    metrics = {
        "nll": float(sum(nll_values) / max(len(nll_values), 1)),
        "brier": float(sum(brier_values) / max(len(brier_values), 1)),
        "ece": expected_calibration_error(confidences, corrects),
        "unknown_accuracy": unknown_correct / max(unknown_total, 1),
        "known_accuracy": known_correct / max(known_total, 1),
        "unknown_count": float(unknown_total),
        "known_count": float(known_total),
        "nll_sum": float(sum(nll_values)),
        "brier_sum": float(sum(brier_values)),
        "unknown_correct": float(unknown_correct),
        "known_correct": float(known_correct),
        "confidences": confidences,
        "corrects": corrects,
        "per_example": per_example,
        "constraint_violations": violations,
        "ineligible_probability_sum": ineligible_mass,
    }
    return loss, metrics


def _iter_batches(dataset: InMemorySupervisedDataset, batch_size: int) -> list[list[int]]:
    indices = list(range(len(dataset)))
    return [indices[start : start + batch_size] for start in range(0, len(indices), batch_size)]


def train_supervised(
    policy: TrainablePolicy,
    train_data: InMemorySupervisedDataset,
    validation_data: InMemorySupervisedDataset,
    config: TrainingConfig,
    device: torch.device,
    resume_state: dict[str, Any] | None = None,
    logger: ExperimentLogger | None = None,
) -> dict[str, Any]:
    policy.transformer.train()
    for parameter in policy.transformer.parameters():
        parameter.requires_grad = True
    optimizer = build_optimizer(
        policy.transformer.parameters(), config, learning_rate=config.encoder_lr()
    )
    if train_data is validation_data:
        raise ContractError("supervised validation cannot reuse the training dataset object")
    require_records(train_data.examples, "train", "ownership")
    require_records(validation_data.examples, "validation", "ownership")
    best = float("inf")
    stale = 0
    start_epoch = 0
    best_state = {
        key: value.detach().cpu().clone() for key, value in policy.transformer.state_dict().items()
    }
    history: list[dict[str, float]] = []
    if resume_state:
        if "supervisedOptimizer" in resume_state:
            optimizer.load_state_dict(resume_state["supervisedOptimizer"])
        start_epoch = int(resume_state.get("epoch", 0))
        best = float(resume_state.get("best_validation_nll", best))
        stale = int(resume_state.get("early_stopping_stale", 0))
        if "best_state" in resume_state:
            best_state = resume_state["best_state"]
        history = list(resume_state.get("history", []))
    steps_per_epoch = len(_iter_batches(train_data, config.batch_size))
    saved_step = (resume_state or {}).get("global_step")
    observer = StepObserver(
        logger,
        device,
        start_step=start_epoch * steps_per_epoch if saved_step is None else int(saved_step),
    )
    observer.total_steps = observer.step + steps_per_epoch * max(
        config.supervised_epochs - start_epoch, 0
    )
    for epoch in range(start_epoch, config.supervised_epochs):
        nll_sum = 0.0
        card_count = 0.0
        epoch_started = time.perf_counter()
        observer.restart_clock()
        for batch_indices in _iter_batches(train_data, config.batch_size):
            with observer.phase("data"):
                batch = collate_supervised([train_data[index] for index in batch_indices], device)
            with observer.phase("forward", on_device=True):
                encoded = policy.transformer(batch["observation_vectors"], batch["event_batch"])
            with observer.phase("loss"):
                loss, metrics = masked_ownership_loss(
                    encoded["ownership_logits"],
                    batch["true_owners"],
                    batch["unresolved_mask"],
                    batch["unknown_owner_mask"],
                    batch["constraints"],
                    batch["eligible_owners"],
                )
            if not torch.isfinite(loss):
                raise ContractError("nonfinite supervised loss")
            optimizer.zero_grad()
            with observer.phase("backward", on_device=True):
                loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(policy.transformer.parameters(), config.grad_clip)
            if not torch.isfinite(grad_norm):
                raise ContractError("nonfinite supervised gradient")
            with observer.phase("optimizer", on_device=True):
                optimizer.step()
            nll_sum += metrics["nll_sum"]
            card_count += metrics["unknown_count"]
            observer.end_step(
                {
                    "train/loss": float(loss.detach()),
                    "train/grad_norm": grad_norm,
                    "train/learning_rate": float(optimizer.param_groups[0]["lr"]),
                },
                samples=len(batch_indices),
                epoch=epoch,
            )
        observer.flush(epoch)
        validation_started = time.perf_counter()
        validation = evaluate_supervised(policy, validation_data, config, device)
        validation_seconds = time.perf_counter() - validation_started
        if not math.isfinite(validation["nll"]):
            raise ContractError("nonfinite supervised validation loss")
        history.append(
            {
                "epoch": float(epoch),
                # Weighted by cards, like the validation loss it is compared with.
                "train_loss": nll_sum / max(card_count, 1.0),
                **validation,
            }
        )
        if validation["nll"] < best:
            best = validation["nll"]
            stale = 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in policy.transformer.state_dict().items()
            }
        else:
            stale += 1
        stopped = stale >= config.early_stopping_patience
        if logger is not None:
            logger.emit(
                "epoch",
                {
                    **ownership_metrics(validation),
                    "train/epoch_loss": history[-1]["train_loss"],
                    "validation/best_loss": best,
                    "validation/loss_gap": validation["nll"] - history[-1]["train_loss"],
                    "validation/early_stopping_stale": stale,
                    "validation/early_stopped": stopped,
                    "performance/epoch_seconds": validation_started - epoch_started,
                    "performance/validation_seconds": validation_seconds,
                },
                step=observer.step,
                epoch=epoch,
                record=history[-1],
            )
        if stopped:
            break
        policy.transformer.train()
    latest_state = {
        key: value.detach().cpu().clone() for key, value in policy.transformer.state_dict().items()
    }
    policy.transformer.load_state_dict(best_state)
    return {
        "history": history,
        "best_validation_nll": best,
        "optimizer": optimizer,
        "best_state": best_state,
        "latest_state": latest_state,
        "epoch": len(history),
        "early_stopping_stale": stale,
        "global_step": observer.step,
    }


def ownership_metrics(validation: dict[str, Any]) -> dict[str, float]:
    """Name the results of `evaluate_supervised` for the log.

    `baseline_ece` is left out because sound labels make it 0 by definition.
    """
    metrics = {
        "validation/loss": validation["nll"],
        "validation/games": validation["evaluated_games"],
        "validation/records": sum(row["examples"] for row in validation["by_difficulty"].values()),
        "ownership/nll": validation["nll"],
        "ownership/unknown_accuracy": validation["unknown_accuracy"],
        "ownership/brier": validation["brier"],
        "ownership/ece": validation["ece"],
        "ownership/constraint_violation_rate": validation["constraint_violation_rate"],
        "ownership/ineligible_probability": validation["ineligible_probability"],
        "ownership/unknown_cards": validation["unknown_count"],
        "ownership/known_cards": validation["known_count"],
        "ownership/uniform_baseline_nll": validation["baseline_nll"],
        "ownership/uniform_baseline_accuracy": validation["baseline_unknown_accuracy"],
        "ownership/uniform_baseline_brier": validation["baseline_brier"],
    }
    if validation["known_count"]:
        metrics["ownership/known_accuracy"] = validation["known_accuracy"]
    for prefix, groups in (
        ("ownership/by_difficulty", validation["by_difficulty"]),
        ("ownership/by_history", validation["by_history"]),
    ):
        for group, row in groups.items():
            for name, value in row.items():
                metrics[f"{prefix}/{group}/{name}"] = value
    return metrics


def _grouped(groups: dict[str, list[tuple[int, int, float]]]) -> dict[str, dict[str, float]]:
    rows = {}
    for name, items in sorted(groups.items()):
        cards = sum(count for count, _correct, _nll in items)
        rows[name] = {"examples": float(len(items))}
        if cards:
            rows[name]["unknown_accuracy"] = sum(correct for _, correct, _ in items) / cards
            rows[name]["nll"] = sum(nll for _, _, nll in items) / cards
    return rows


def evaluate_supervised(
    policy: TrainablePolicy,
    dataset: InMemorySupervisedDataset,
    config: TrainingConfig,
    device: torch.device,
) -> dict[str, Any]:
    policy.transformer.eval()
    unknown_count = 0.0
    known_count = 0.0
    unknown_correct = 0.0
    known_correct = 0.0
    nll_sum = 0.0
    brier_sum = 0.0
    violations = 0.0
    ineligible_mass = 0.0
    confidences: list[float] = []
    corrects: list[int] = []
    games = set()
    difficulty_groups: dict[str, list[tuple[int, int, float]]] = {}
    history_groups: dict[str, list[tuple[int, int, float]]] = {}
    with torch.no_grad():
        for batch_indices in _iter_batches(dataset, config.batch_size):
            examples = [dataset[index] for index in batch_indices]
            games.update(example.game_id for example in examples)
            batch = collate_supervised(examples, device)
            encoded = policy.transformer(batch["observation_vectors"], batch["event_batch"])
            _loss, metrics = masked_ownership_loss(
                encoded["ownership_logits"],
                batch["true_owners"],
                batch["unresolved_mask"],
                batch["unknown_owner_mask"],
                batch["constraints"],
                batch["eligible_owners"],
            )
            unknown_count += metrics["unknown_count"]
            known_count += metrics["known_count"]
            unknown_correct += metrics["unknown_correct"]
            known_correct += metrics["known_correct"]
            nll_sum += metrics["nll_sum"]
            brier_sum += metrics["brier_sum"]
            violations += metrics["constraint_violations"]
            ineligible_mass += metrics["ineligible_probability_sum"]
            confidences.extend(metrics["confidences"])
            corrects.extend(metrics["corrects"])
            for example, result in zip(examples, metrics["per_example"], strict=True):
                difficulty_groups.setdefault(str(example.difficulty), []).append(result)
                history_groups.setdefault(history_bucket(len(example.history)), []).append(result)
    baseline = evaluate_uniform_owner_baseline(dataset)
    by_depth: dict[str, dict[str, float]] = {}
    for example in dataset.examples:
        depth_key = str(len(example.history))
        by_depth.setdefault(depth_key, {"examples": 0.0})
        by_depth[depth_key]["examples"] += 1.0
    return {
        "nll": nll_sum / max(unknown_count, 1.0),
        "brier": brier_sum / max(unknown_count, 1.0),
        "ece": expected_calibration_error(confidences, corrects),
        "unknown_accuracy": unknown_correct / max(unknown_count, 1.0),
        "known_accuracy": known_correct / max(known_count, 1.0),
        "unknown_count": unknown_count,
        "known_count": known_count,
        "evaluated_games": float(len(games)),
        "constraint_violation_rate": violations / max(unknown_count, 1.0),
        "ineligible_probability": ineligible_mass / max(unknown_count, 1.0),
        "baseline_unknown_accuracy": baseline["unknown_accuracy"],
        "baseline_nll": baseline["nll"],
        "baseline_brier": baseline["brier"],
        "baseline_ece": baseline["ece"],
        "by_difficulty": _grouped(difficulty_groups),
        "by_history": _grouped(history_groups),
        "by_observation_depth": by_depth,
    }


def _baseline_owners(
    example: SupervisedExample | TrainingViewExample,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Owner labels, scored cards and eligible owners of one record."""
    if isinstance(example, TrainingViewExample):
        owners, unknown = example.owners, example.unknown_mask
        eligible = eligible_owners(example.input)
    else:
        owners, unknown = example.true_owners, example.unknown_owner_mask
        eligible = example.constraints != IMPOSSIBLE
        confirmed = example.constraints == CONFIRMED
        rows = confirmed.any(axis=1)
        eligible[rows] = confirmed[rows]
    return owners, example.unresolved_mask & unknown & (owners >= 0), eligible


def evaluate_uniform_owner_baseline(dataset: InMemorySupervisedDataset) -> dict[str, float]:
    """Score a guess that gives each eligible owner of a card the same chance.

    With k eligible owners, one of them the true one, the expected accuracy is
    1/k, the loss ln k and the Brier score 1 - 1/k. Accuracy is the expectation
    over ties broken at random, so it does not depend on the order of the seats.
    """
    sizes: list[np.ndarray] = []
    for example in dataset.examples:
        owners, scored, eligible = _baseline_owners(example)
        cards = np.flatnonzero(scored)
        if not eligible[cards, owners[cards]].all():
            raise ContractError("uniform-owner baseline: a true owner is not eligible")
        sizes.append(eligible[cards].sum(axis=1))
    counts = np.concatenate(sizes) if sizes else np.zeros(0)
    if counts.size == 0:
        return {"unknown_accuracy": 0.0, "nll": 0.0, "brier": 0.0, "ece": 0.0, "unknown_count": 0.0}
    chance = 1.0 / counts
    return {
        "unknown_accuracy": float(chance.mean()),
        "nll": float(np.log(counts).mean()),
        "brier": float((1.0 - chance).mean()),
        # Confidence and expected accuracy are both 1/k.
        "ece": expected_calibration_error(chance.tolist(), chance.tolist()),
        "unknown_count": float(counts.size),
    }
