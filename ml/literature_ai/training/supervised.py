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
from literature_ai.reasoning.constraints import CONFIRMED, IMPOSSIBLE, POSSIBLE
from literature_ai.reasoning.ownership_projection import projected_log_ownership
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
from literature_ai.training.precision import Precision, full_precision
from literature_ai.training.profiling import StepObserver
from literature_ai.training.session import TrainingSession, history_length, micro_batches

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
    if config.production.selection_metric != "nll":
        raise ContractError("supervised training selects by validation nll")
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
    window = config.batch_size * config.production.gradient_accumulation
    steps_per_epoch = batch_count(len(train_data), window)
    saved_step = resumed.get("global_step")
    observer = StepObserver(
        logger,
        device,
        start_step=start_epoch * steps_per_epoch + skip if saved_step is None else int(saved_step),
    )
    observer.total_steps = observer.step + max(
        steps_per_epoch * (config.supervised_epochs - start_epoch) - skip, 0
    )
    session = TrainingSession(
        config,
        device,
        optimizer,
        config.encoder_lr(),
        observer.total_steps,
        resumed.get("session"),
    )
    baseline: dict[str, float] = {}

    def state(epoch: int, minibatch: int) -> dict[str, Any]:
        current = {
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
        extra = session.state()
        if extra:
            current["session"] = extra
        return current

    def store(epoch: int, minibatch: int) -> None:
        if save is not None:
            save(state(epoch, minibatch))
            session.saved(observer.step)

    def validate(epoch: int) -> tuple[dict[str, Any], float]:
        nonlocal best, stale, best_state
        started = time.perf_counter()
        validation = evaluate_supervised(policy, validation_data, config, device, baseline)
        seconds = time.perf_counter() - started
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
        if session.improved(validation["nll"], best):
            best = validation["nll"]
            stale = 0
            best_state = _cpu_state(policy)
        else:
            stale += 1
        policy.transformer.train()
        return validation, seconds

    def report(event: str, epoch: int, validation: dict[str, Any], **timings: float) -> None:
        if logger is None:
            return
        logger.emit(
            event,
            {
                **ownership_metrics(validation),
                "train/epoch_loss": history[-1]["train_loss"],
                "validation/best_loss": best,
                "validation/loss_gap": validation["nll"] - history[-1]["train_loss"],
                "validation/early_stopping_stale": stale,
                "validation/early_stopped": stale >= config.early_stopping_patience,
                **{f"performance/{name}": value for name, value in timings.items()},
            },
            step=observer.step,
            epoch=epoch,
            record=history[-1],
        )

    saved_at: tuple[int, int] | None = None
    epoch = start_epoch
    minibatch = skip

    def current() -> dict[str, Any]:
        return state(epoch, minibatch)

    with session.guarded(save):
        # A run that had already stopped early does not start again when it is resumed.
        while epoch < config.supervised_epochs and stale < config.early_stopping_patience:
            session.stop_reason = session.budget(observer.step)
            if session.stop_reason is not None:
                break
            epoch_started = time.perf_counter()
            observer.restart_clock()
            order = EpochOrder(config.seed, epoch, config.shuffle_buffer)
            batches = train_data.batches(window, order, skip)
            minibatch = skip
            session.mark(current)
            while True:
                with observer.phase("data"):
                    records = next(batches, None)
                    if records is None:
                        break
                    if not session.custom_update:
                        batch = collate_supervised(records, device, config.pin_memory)
                if session.custom_update:
                    nll, cards, metrics = _update_window(
                        policy, session, records, config, device, observer
                    )
                else:
                    session.safe = False
                    nll, cards, metrics = _train_step(policy, optimizer, batch, config, observer)
                nll_sum += nll
                card_count += cards
                minibatch += 1
                metrics.update(session.progress(len(train_data), minibatch, steps_per_epoch))
                observer.end_step(metrics, samples=len(records), epoch=epoch)
                session.mark(current)
                if minibatch >= steps_per_epoch:
                    continue
                if session.validates_step(observer.step):
                    observer.flush(epoch)
                    validation, seconds = validate(epoch)
                    report("validation", epoch, validation, validation_seconds=seconds)
                    observer.restart_clock()
                    if stale >= config.early_stopping_patience:
                        break
                session.stop_reason = session.budget(observer.step)
                if session.stop_reason is not None:
                    break
                if save is not None and session.checkpoint_due(observer.step):
                    store(epoch, minibatch)
            observer.flush(epoch)
            if session.stop_reason is not None or stale >= config.early_stopping_patience:
                break
            if session.validates_epoch(epoch, config.supervised_epochs):
                epoch_seconds = time.perf_counter() - epoch_started
                validation, seconds = validate(epoch)
                report(
                    "epoch",
                    epoch,
                    validation,
                    epoch_seconds=epoch_seconds,
                    validation_seconds=seconds,
                )
            elif logger is not None:
                logger.emit(
                    "epoch",
                    {
                        "train/epoch_loss": nll_sum / max(card_count, 1.0),
                        "performance/epoch_seconds": time.perf_counter() - epoch_started,
                    },
                    step=observer.step,
                    epoch=epoch,
                )
            policy.transformer.train()
            nll_sum, card_count, skip = 0.0, 0.0, 0
            epoch += 1
            minibatch = 0
            if save is not None and epoch % config.checkpoint_frequency == 0:
                store(epoch, 0)
                saved_at = (epoch, 0)
        if save is not None and saved_at != (epoch, minibatch):
            store(epoch, minibatch)
    latest_state = _cpu_state(policy)
    policy.transformer.load_state_dict(best_state)
    result = {**state(epoch, minibatch), "latest_state": latest_state}
    if session.stop_reason is not None:
        result["stop_reason"] = session.stop_reason
    return result


def _update_window(
    policy: TrainablePolicy,
    session: TrainingSession,
    records: list[Any],
    config: TrainingConfig,
    device: torch.device,
    observer: StepObserver,
) -> tuple[float, float, dict[str, float]]:
    """One update from several passes. Each pass counts by its number of scored cards."""
    parts = micro_batches(records, config.batch_size, config.production)
    session.prepare_update(observer.step)
    counts = [sum(int(_baseline_owners(record)[1].sum()) for record in part) for part in parts]
    expected = max(sum(counts), 1)
    sums = torch.zeros(3, dtype=torch.float64, device=device)
    for part, count in zip(parts, counts, strict=True):
        with observer.phase("data"):
            batch = collate_supervised(part, device, config.pin_memory)
        with observer.phase("forward", on_device=True), session.precision.autocast():
            encoded = policy.transformer(batch["observation_vectors"], batch["event_batch"])
        with observer.phase("loss", on_device=True):
            loss, checks = ownership_loss(
                full_precision(encoded["ownership_logits"]),
                batch["true_owners"],
                batch["unresolved_mask"],
                batch["unknown_owner_mask"],
                batch["constraints"],
            )
        sums += checks
        with observer.phase("backward", on_device=True):
            session.precision.backward(loss * (count / expected))
    total, cards, excluded = sums.tolist()
    check_ownership_labels(cards, excluded)
    parameters = list(policy.transformer.parameters())
    loss_value = total / cards
    with observer.phase("optimizer", on_device=True):
        norm = session.apply_update(parameters, loss_value, "supervised")
    metrics = {
        "train/loss": loss_value,
        "train/grad_norm": norm,
        "train/learning_rate": float(session.optimizer.param_groups[0]["lr"]),
        **session.update_metrics(records, parts),
    }
    return total, cards, metrics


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
    for name in (
        "projected_nll",
        "projected_brier",
        "projected_ece",
        "projected_unknown_accuracy",
        "projected_known_accuracy",
        "projected_constraint_violation_rate",
        "projected_ineligible_probability",
        "projected_normalization_max_error",
        "projected_nonfinite_count",
    ):
        if name in validation:
            metrics[f"ownership/{name}"] = validation[name]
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


def evaluate_supervised(
    policy: TrainablePolicy,
    dataset: Records,
    config: TrainingConfig,
    device: torch.device,
    known_baseline: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Measure a whole split in stored order. Only sums are kept between batches.

    `known_baseline` is filled on the first call and reused on later ones.
    """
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
    projected_totals = dict.fromkeys(totals, 0.0)
    projected_calibration = np.zeros_like(calibration)
    normalization_max_error = 0.0
    nonfinite_count = 0
    baseline = _UniformBaseline()
    games: set[str] = set()
    by_difficulty, by_history = _Groups(), _Groups()
    depths: Counter[str] = Counter()
    settings = config.production
    precision = Precision(settings.precision, device)
    size = settings.validation_batch_size or config.batch_size
    reuse = bool(known_baseline)
    with torch.no_grad():
        for records in _evaluation_batches(dataset, size, config):
            batch = collate_supervised(records, device, config.pin_memory)
            with precision.autocast():
                encoded = policy.transformer(batch["observation_vectors"], batch["event_batch"])
            measured = ownership_statistics(
                full_precision(encoded["ownership_logits"]),
                batch["true_owners"],
                batch["unresolved_mask"],
                batch["unknown_owner_mask"],
                batch["constraints"],
                batch["eligible_owners"],
            )
            for name in totals:
                totals[name] += measured[name]
            calibration += measured["calibration"]
            # The historical metrics above are unchanged. Measure the actor's
            # observation-only projection separately, with the same owner labels
            # and scored-card mask. Labels are not used to construct eligibility.
            eligible = batch["eligible_owners"] & (batch["constraints"] != IMPOSSIBLE)
            confirmed = batch["constraints"] == CONFIRMED
            eligible = torch.where(
                confirmed.any(dim=-1, keepdim=True), eligible & confirmed, eligible
            )
            projected = projected_log_ownership(encoded["ownership_logits"], eligible)
            # Statistics uses log_softmax; already-normalized log probabilities
            # are equivalent logits, and -inf for ineligible seats is intentional.
            projected_measured = ownership_statistics(
                projected,
                batch["true_owners"],
                batch["unresolved_mask"],
                batch["unknown_owner_mask"],
                torch.where(eligible, POSSIBLE, IMPOSSIBLE),
                eligible,
            )
            for name in projected_totals:
                projected_totals[name] += projected_measured[name]
            projected_calibration += projected_measured["calibration"]
            probabilities = projected.exp()
            finite = torch.isfinite(probabilities)
            nonfinite_count += int((~finite).sum().item())
            expected = eligible.any(dim=-1).to(probabilities.dtype)
            errors = (probabilities.sum(dim=-1) - expected).abs()
            normalization_max_error = max(
                normalization_max_error,
                float(errors.nan_to_num(nan=float("inf")).max().item()),
            )
            for record, result in zip(records, measured["per_example"], strict=True):
                if not reuse:
                    baseline.add(record)
                games.add(record.game_id)
                length = history_length(record)
                by_difficulty.add(str(record.difficulty), result)
                by_history.add(history_bucket(length), result)
                depths[str(length)] += 1
    unknown = max(totals["unknown_count"], 1.0)
    guess = dict(known_baseline) if reuse and known_baseline else baseline.result()
    if known_baseline is not None and not reuse:
        known_baseline.update(guess)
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
        "projected_nll": projected_totals["nll_sum"] / unknown,
        "projected_brier": projected_totals["brier_sum"] / unknown,
        "projected_ece": calibration_error(projected_calibration),
        "projected_unknown_accuracy": projected_totals["unknown_correct"] / unknown,
        "projected_known_accuracy": (
            projected_totals["known_correct"] / max(projected_totals["known_count"], 1.0)
        ),
        "projected_constraint_violation_rate": projected_totals["constraint_violations"] / unknown,
        "projected_ineligible_probability": projected_totals["ineligible_probability_sum"] / unknown,
        "projected_normalization_max_error": normalization_max_error,
        "projected_nonfinite_count": nonfinite_count,
        "baseline_unknown_accuracy": guess["unknown_accuracy"],
        "baseline_nll": guess["nll"],
        "baseline_brier": guess["brier"],
        "baseline_ece": guess["ece"],
        "by_difficulty": by_difficulty.rows(),
        "by_history": by_history.rows(),
        "by_observation_depth": {name: {"examples": float(n)} for name, n in depths.items()},
    }


def _evaluation_batches(dataset: Records, size: int, config: TrainingConfig):
    settings = config.production
    if settings.max_batch_events is None:
        yield from dataset.batches(size)
        return
    for records in dataset.batches(size):
        yield from micro_batches(records, size, settings)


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
