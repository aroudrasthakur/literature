from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch import nn

from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.seats import PLAYER_COUNT
from literature_ai.data.collate import collate_supervised
from literature_ai.data.dataset import ListRecords
from literature_ai.data.encoding import EncodedView
from literature_ai.data.ordering import EpochOrder, batch_count
from literature_ai.data.records import StreamedRecords
from literature_ai.data.schema import SupervisedExample
from literature_ai.data.training_view import TrainingViewExample, eligible_owners
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.reasoning.constraints import CONFIRMED, IMPOSSIBLE
from literature_ai.training.config import TrainingConfig, build_optimizer
from literature_ai.training.metrics import ExperimentLogger
from literature_ai.training.ownership import (
    CALIBRATION_BINS,
    calibration_error,
    check_ownership_labels,
    expected_calibration_error,
    masked_ownership_loss,
    ownership_loss,
    ownership_statistics,
)
from literature_ai.training.profiling import StepObserver

__all__ = ["expected_calibration_error", "masked_ownership_loss"]

Records = ListRecords | StreamedRecords

# First history length of each reported group.
HISTORY_BUCKETS = (0, 32, 64, 128, 256)


def history_bucket(length: int) -> str:
    index = max(place for place, start in enumerate(HISTORY_BUCKETS) if length >= start)
    if index + 1 == len(HISTORY_BUCKETS):
        return f"{HISTORY_BUCKETS[index]:03d}-up"
    return f"{HISTORY_BUCKETS[index]:03d}-{HISTORY_BUCKETS[index + 1] - 1:03d}"


def train_supervised(
    policy: TrainablePolicy,
    train_data: Records,
    validation_data: Records,
    config: TrainingConfig,
    device: torch.device,
    resume_state: dict[str, Any] | None = None,
    logger: ExperimentLogger | None = None,
    save: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Train the encoder. `save` receives the state after epochs, and between steps if asked.

    A state holds everything that a later call needs as `resume_state` to go on
    as if it had never stopped, apart from the weights and the random generators.
    """
    policy.transformer.train()
    for parameter in policy.transformer.parameters():
        parameter.requires_grad = True
    optimizer = build_optimizer(
        policy.transformer.parameters(), config, learning_rate=config.encoder_lr()
    )
    if train_data is validation_data:
        raise ContractError("supervised validation cannot reuse the training dataset object")
    train_data.require("train", "ownership")
    validation_data.require("validation", "ownership")
    resumed = resume_state or {}
    if "supervisedOptimizer" in resumed:
        optimizer.load_state_dict(resumed["supervisedOptimizer"])
    start_epoch = int(resumed.get("epoch", 0))
    skip = int(resumed.get("minibatch", 0))
    best = float(resumed.get("best_validation_nll", math.inf))
    stale = int(resumed.get("early_stopping_stale", 0))
    best_state = resumed.get("best_state") or _cpu_state(policy)
    history: list[dict[str, Any]] = list(resumed.get("history", []))
    nll_sum, card_count = resumed.get("epoch_totals") or (0.0, 0.0)
    steps_per_epoch = batch_count(len(train_data), config.batch_size)
    saved_step = resumed.get("global_step")
    observer = StepObserver(
        logger,
        device,
        start_step=start_epoch * steps_per_epoch + skip if saved_step is None else int(saved_step),
    )
    observer.total_steps = observer.step + max(
        steps_per_epoch * (config.supervised_epochs - start_epoch) - skip, 0
    )

    def state(epoch: int, minibatch: int) -> dict[str, Any]:
        return {
            "history": history,
            "best_validation_nll": best,
            "optimizer": optimizer,
            "best_state": best_state,
            "epoch": epoch,
            "minibatch": minibatch,
            "epoch_totals": (nll_sum, card_count),
            "early_stopping_stale": stale,
            "global_step": observer.step,
        }

    saved_at: tuple[int, int] | None = None
    epoch = start_epoch
    # A run that had already stopped early does not start again when it is resumed.
    while epoch < config.supervised_epochs and stale < config.early_stopping_patience:
        epoch_started = time.perf_counter()
        observer.restart_clock()
        order = EpochOrder(config.seed, epoch, config.shuffle_buffer)
        batches = train_data.batches(config.batch_size, order, skip)
        minibatch = skip
        while True:
            with observer.phase("data"):
                records = next(batches, None)
                if records is None:
                    break
                batch = collate_supervised(records, device, config.pin_memory)
            nll, cards, metrics = _train_step(policy, optimizer, batch, config, observer)
            nll_sum += nll
            card_count += cards
            minibatch += 1
            observer.end_step(metrics, samples=len(records), epoch=epoch)
            if (
                save is not None
                and config.checkpoint_every_steps is not None
                and observer.step % config.checkpoint_every_steps == 0
                and minibatch < steps_per_epoch
            ):
                save(state(epoch, minibatch))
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
            best_state = _cpu_state(policy)
        else:
            stale += 1
        if logger is not None:
            logger.emit(
                "epoch",
                {
                    **ownership_metrics(validation),
                    "train/epoch_loss": history[-1]["train_loss"],
                    "validation/best_loss": best,
                    "validation/loss_gap": validation["nll"] - history[-1]["train_loss"],
                    "validation/early_stopping_stale": stale,
                    "validation/early_stopped": stale >= config.early_stopping_patience,
                    "performance/epoch_seconds": validation_started - epoch_started,
                    "performance/validation_seconds": validation_seconds,
                },
                step=observer.step,
                epoch=epoch,
                record=history[-1],
            )
        policy.transformer.train()
        nll_sum, card_count, skip = 0.0, 0.0, 0
        epoch += 1
        if save is not None and epoch % config.checkpoint_frequency == 0:
            save(state(epoch, 0))
            saved_at = (epoch, 0)
    if save is not None and saved_at != (epoch, 0):
        save(state(epoch, 0))
    latest_state = _cpu_state(policy)
    policy.transformer.load_state_dict(best_state)
    return {**state(epoch, 0), "latest_state": latest_state}


def _cpu_state(policy: TrainablePolicy) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone() for key, value in policy.transformer.state_dict().items()
    }


def _train_step(
    policy: TrainablePolicy,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, Any],
    config: TrainingConfig,
    observer: StepObserver,
) -> tuple[float, float, dict[str, float]]:
    """One update. Everything it must check is read from the device at once."""
    with observer.phase("forward", on_device=True):
        encoded = policy.transformer(batch["observation_vectors"], batch["event_batch"])
    with observer.phase("loss", on_device=True):
        loss, checks = ownership_loss(
            encoded["ownership_logits"],
            batch["true_owners"],
            batch["unresolved_mask"],
            batch["unknown_owner_mask"],
            batch["constraints"],
        )
    optimizer.zero_grad()
    with observer.phase("backward", on_device=True):
        loss.backward()
    grad_norm = nn.utils.clip_grad_norm_(policy.transformer.parameters(), config.grad_clip)
    values = torch.cat([checks, torch.stack([loss.detach(), grad_norm]).to(checks.dtype)]).tolist()
    nll_sum, cards, excluded, loss_value, norm = values
    check_ownership_labels(cards, excluded)
    if not math.isfinite(loss_value):
        raise ContractError("nonfinite supervised loss")
    if not math.isfinite(norm):
        raise ContractError("nonfinite supervised gradient")
    with observer.phase("optimizer", on_device=True):
        optimizer.step()
    metrics = {
        "train/loss": loss_value,
        "train/grad_norm": norm,
        "train/learning_rate": float(optimizer.param_groups[0]["lr"]),
    }
    return nll_sum, cards, metrics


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


class _Groups:
    """Examples, unknown cards, correct ones and summed loss of each group."""

    def __init__(self) -> None:
        self.sums: dict[str, np.ndarray] = {}

    def add(self, name: str, result: np.ndarray) -> None:
        self.sums[name] = self.sums.get(name, np.zeros(4)) + np.array([1.0, *result])

    def rows(self) -> dict[str, dict[str, float]]:
        rows = {}
        for name, (examples, cards, correct, nll) in sorted(self.sums.items()):
            rows[name] = {"examples": float(examples)}
            if cards:
                rows[name]["unknown_accuracy"] = float(correct / cards)
                rows[name]["nll"] = float(nll / cards)
        return rows


def _history_length(record: Any) -> int:
    return record.history_length if isinstance(record, EncodedView) else len(record.history)


def evaluate_supervised(
    policy: TrainablePolicy,
    dataset: Records,
    config: TrainingConfig,
    device: torch.device,
) -> dict[str, Any]:
    """Measure a whole split in stored order. Only sums are kept between batches."""
    policy.transformer.eval()
    totals = dict.fromkeys(
        (
            "unknown_count",
            "known_count",
            "unknown_correct",
            "known_correct",
            "nll_sum",
            "brier_sum",
            "constraint_violations",
            "ineligible_probability_sum",
        ),
        0.0,
    )
    calibration = np.zeros((3, CALIBRATION_BINS))
    baseline = _UniformBaseline()
    games: set[str] = set()
    by_difficulty, by_history = _Groups(), _Groups()
    depths: Counter[str] = Counter()
    with torch.no_grad():
        for records in dataset.batches(config.batch_size):
            batch = collate_supervised(records, device, config.pin_memory)
            encoded = policy.transformer(batch["observation_vectors"], batch["event_batch"])
            measured = ownership_statistics(
                encoded["ownership_logits"],
                batch["true_owners"],
                batch["unresolved_mask"],
                batch["unknown_owner_mask"],
                batch["constraints"],
                batch["eligible_owners"],
            )
            for name in totals:
                totals[name] += measured[name]
            calibration += measured["calibration"]
            for record, result in zip(records, measured["per_example"], strict=True):
                baseline.add(record)
                games.add(record.game_id)
                length = _history_length(record)
                by_difficulty.add(str(record.difficulty), result)
                by_history.add(history_bucket(length), result)
                depths[str(length)] += 1
    unknown = max(totals["unknown_count"], 1.0)
    guess = baseline.result()
    return {
        "nll": totals["nll_sum"] / unknown,
        "brier": totals["brier_sum"] / unknown,
        "ece": calibration_error(calibration),
        "unknown_accuracy": totals["unknown_correct"] / unknown,
        "known_accuracy": totals["known_correct"] / max(totals["known_count"], 1.0),
        "unknown_count": totals["unknown_count"],
        "known_count": totals["known_count"],
        "evaluated_games": float(len(games)),
        "constraint_violation_rate": totals["constraint_violations"] / unknown,
        "ineligible_probability": totals["ineligible_probability_sum"] / unknown,
        "baseline_unknown_accuracy": guess["unknown_accuracy"],
        "baseline_nll": guess["nll"],
        "baseline_brier": guess["brier"],
        "baseline_ece": guess["ece"],
        "by_difficulty": by_difficulty.rows(),
        "by_history": by_history.rows(),
        "by_observation_depth": {name: {"examples": float(n)} for name, n in depths.items()},
    }


def _baseline_owners(
    example: SupervisedExample | TrainingViewExample | EncodedView,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Owner labels, scored cards and eligible owners of one record."""
    if isinstance(example, EncodedView):
        owners = example.owners
        return owners, example.unknown_mask & (owners >= 0), example.eligible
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


class _UniformBaseline:
    """Counts scored cards by how many owners were eligible."""

    def __init__(self) -> None:
        self.cards = np.zeros(PLAYER_COUNT + 1)

    def add(self, example: SupervisedExample | TrainingViewExample | EncodedView) -> None:
        owners, scored, eligible = _baseline_owners(example)
        cards = np.flatnonzero(scored)
        if not eligible[cards, owners[cards]].all():
            raise ContractError("uniform-owner baseline: a true owner is not eligible")
        self.cards += np.bincount(eligible[cards].sum(axis=1), minlength=PLAYER_COUNT + 1)

    def result(self) -> dict[str, float]:
        total = float(self.cards.sum())
        # Each scored card has at least its true owner.
        owners, share = np.arange(1, PLAYER_COUNT + 1), self.cards[1:] / max(total, 1.0)
        return {
            "unknown_accuracy": float((share / owners).sum()),
            "nll": float((share * np.log(owners)).sum()),
            "brier": float((share * (1.0 - 1.0 / owners)).sum()),
            # Confidence and expected accuracy are both 1/k.
            "ece": 0.0,
            "unknown_count": total,
        }


def evaluate_uniform_owner_baseline(dataset: Records) -> dict[str, float]:
    """Score a guess that gives each eligible owner of a card the same chance.

    With k eligible owners, one of them the true one, the expected accuracy is
    1/k, the loss ln k and the Brier score 1 - 1/k. Accuracy is the expectation
    over ties broken at random, so it does not depend on the order of the seats.
    """
    baseline = _UniformBaseline()
    for records in dataset.batches(256):
        for record in records:
            baseline.add(record)
    return baseline.result()
