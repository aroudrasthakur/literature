from __future__ import annotations

from typing import Any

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
    best_state = {
        key: value.detach().cpu().clone() for key, value in policy.transformer.state_dict().items()
    }
    history: list[dict[str, float]] = []
    for epoch in range(config.supervised_epochs):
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
    policy.transformer.load_state_dict(best_state)
    return {
        "history": history,
        "best_validation_nll": best,
        "optimizer": optimizer,
        "best_state": best_state,
    }


def evaluate_supervised(
    policy: TrainablePolicy,
    dataset: InMemorySupervisedDataset,
    config: TrainingConfig,
    device: torch.device,
) -> dict[str, float]:
    policy.transformer.eval()
    totals = {
        "nll": 0.0,
        "brier": 0.0,
        "ece": 0.0,
        "unknown_accuracy": 0.0,
        "known_accuracy": 0.0,
        "unknown_count": 0.0,
        "known_count": 0.0,
    }
    batches = 0
    with torch.no_grad():
        for batch_indices in _iter_batches(dataset, config.batch_size):
            batch = collate_supervised([dataset[index] for index in batch_indices], device)
            encoded = policy.transformer(batch["observation_vectors"], batch["event_batch"])
            _loss, metrics = masked_ownership_loss(
                encoded["ownership_logits"],
                batch["true_owners"],
                batch["unresolved_mask"],
                batch["unknown_owner_mask"],
                batch["constraints"],
            )
            for key in totals:
                totals[key] += metrics[key]
            batches += 1
    return {key: value / max(batches, 1) for key, value in totals.items()}
