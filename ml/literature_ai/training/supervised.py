from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from literature_ai.contracts.errors import ContractError
from literature_ai.data.collate import collate_supervised
from literature_ai.data.dataset import InMemorySupervisedDataset
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.reasoning.constraints import IMPOSSIBLE
from literature_ai.training.config import TrainingConfig, build_optimizer


def expected_calibration_error(
    confidences: list[float],
    corrects: list[int],
    bins: int = 10,
) -> float:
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
            if (confidence > lower or index == 0) and confidence <= upper
        ]
        if not members:
            continue
        accuracy = sum(corrects[item] for item in members) / len(members)
        mean_confidence = sum(confidences[item] for item in members) / len(members)
        error += (len(members) / total) * abs(accuracy - mean_confidence)
    return error


def masked_ownership_loss(
    logits: torch.Tensor,
    true_owners: torch.Tensor,
    unresolved_mask: torch.Tensor,
    unknown_owner_mask: torch.Tensor,
    constraints: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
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
    for batch_index in range(batch):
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
    if not losses:
        raise ContractError("supervised batch has no unknown unresolved labels")
    loss = torch.stack(losses).mean()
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
        "constraint_violations": 0.0,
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
) -> dict[str, Any]:
    policy.transformer.train()
    for parameter in policy.transformer.parameters():
        parameter.requires_grad = True
    optimizer = build_optimizer(
        policy.transformer.parameters(), config, learning_rate=config.encoder_lr()
    )
    if train_data is validation_data:
        raise ContractError("supervised validation cannot reuse the training dataset object")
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
    for epoch in range(start_epoch, config.supervised_epochs):
        epoch_losses = []
        for batch_indices in _iter_batches(train_data, config.batch_size):
            batch = collate_supervised([train_data[index] for index in batch_indices], device)
            encoded = policy.transformer(batch["observation_vectors"], batch["event_batch"])
            loss, _metrics = masked_ownership_loss(
                encoded["ownership_logits"],
                batch["true_owners"],
                batch["unresolved_mask"],
                batch["unknown_owner_mask"],
                batch["constraints"],
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.transformer.parameters(), config.grad_clip)
            optimizer.step()
            epoch_losses.append(float(loss.detach()))
        validation = evaluate_supervised(policy, validation_data, config, device)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": float(sum(epoch_losses) / max(len(epoch_losses), 1)),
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
            if stale >= config.early_stopping_patience:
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
    }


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
    confidences: list[float] = []
    corrects: list[int] = []
    games = set()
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
            )
            unknown_count += metrics["unknown_count"]
            known_count += metrics["known_count"]
            unknown_correct += metrics["unknown_correct"]
            known_correct += metrics["known_correct"]
            nll_sum += metrics["nll_sum"]
            brier_sum += metrics["brier_sum"]
            confidences.extend(metrics["confidences"])
            corrects.extend(metrics["corrects"])
    baseline = evaluate_uniform_owner_baseline(dataset)
    by_difficulty: dict[str, dict[str, float]] = {}
    by_depth: dict[str, dict[str, float]] = {}
    for example in dataset.examples:
        difficulty_key = str(example.difficulty)
        depth_key = str(len(example.history))
        by_difficulty.setdefault(difficulty_key, {"examples": 0.0})
        by_depth.setdefault(depth_key, {"examples": 0.0})
        by_difficulty[difficulty_key]["examples"] += 1.0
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
        "constraint_violation_rate": 0.0,
        "baseline_unknown_accuracy": baseline["unknown_accuracy"],
        "baseline_nll": baseline["nll"],
        "baseline_brier": baseline["brier"],
        "baseline_ece": baseline["ece"],
        "by_difficulty": by_difficulty,
        "by_observation_depth": by_depth,
    }


def evaluate_uniform_owner_baseline(dataset: InMemorySupervisedDataset) -> dict[str, float]:
    unknown_count = 0
    unknown_correct = 0
    nll_sum = 0.0
    brier_sum = 0.0
    confidences: list[float] = []
    corrects: list[int] = []
    for example in dataset.examples:
        owners = example.owners if hasattr(example, "owners") else example.true_owners
        unknown_mask = (
            example.unknown_mask if hasattr(example, "unknown_mask") else example.unknown_owner_mask
        )
        constraints = (
            example.constraints
            if hasattr(example, "constraints")
            else np.ones((owners.shape[0], 6), dtype=np.int8)
        )
        for card in range(owners.shape[0]):
            if not bool(example.unresolved_mask[card]) or not bool(unknown_mask[card]):
                continue
            owner = int(owners[card])
            if owner < 0:
                continue
            feasible = [
                seat for seat in range(constraints.shape[1]) if int(constraints[card, seat]) != 0
            ]
            confirmed = [
                seat for seat in range(constraints.shape[1]) if int(constraints[card, seat]) == 2
            ]
            if confirmed:
                feasible = confirmed
            if not feasible:
                raise ContractError("uniform-owner baseline found no feasible owner")
            probability = 1.0 / len(feasible)
            unknown_count += 1
            unknown_correct += (1.0 / len(feasible)) if owner in feasible else 0.0
            nll_sum += float(-np.log(probability if owner in feasible else 1e-12))
            target = np.zeros(constraints.shape[1], dtype=np.float64)
            target[owner] = 1.0
            probs = np.zeros(constraints.shape[1], dtype=np.float64)
            for seat in feasible:
                probs[seat] = probability
            brier_sum += float(np.sum((probs - target) ** 2))
            confidences.append(probability)
            corrects.append(int(owner in feasible))
    return {
        "unknown_accuracy": unknown_correct / max(unknown_count, 1),
        "nll": nll_sum / max(unknown_count, 1),
        "brier": brier_sum / max(unknown_count, 1),
        "ece": expected_calibration_error(confidences, corrects),
        "unknown_count": float(unknown_count),
    }
