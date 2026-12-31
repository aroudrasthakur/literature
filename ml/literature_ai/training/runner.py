from __future__ import annotations

import argparse
import json
import math
import random
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.seats import SEAT_IDS, team_of
from literature_ai.data.records import StreamedRecords
from literature_ai.environments.pettingzoo_env import LiteratureAECEnv
from literature_ai.models.config import ModelConfig
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training.advantages import compute_rollout_advantages, normalize_advantages
from literature_ai.training.checkpoints import (
    RL_STAGES,
    check_outputs,
    check_resume,
    keep_recovery_checkpoint,
    latest_recovery_checkpoint,
    load_training_checkpoint,
    prune_checkpoints,
    restore_training_checkpoint,
    save_training_checkpoint,
    snapshot_policy_checkpoint,
)
from literature_ai.training.config import (
    STAGE_PREDECESSORS,
    TrainingConfig,
    build_optimizer,
    capture_rng_state,
    configure_runtime,
    resolve_device,
    restore_rng_state,
    seat_rng_streams,
)
from literature_ai.training.controllers import PolicyCache
from literature_ai.training.curriculum import CurriculumConfig, CurriculumScheduler
from literature_ai.training.data_plan import DataPlan, TrainingData
from literature_ai.training.difficulty import DifficultySampler, assign_match_difficulties
from literature_ai.training.imitation import (
    _policy_state,
    evaluate_behavior_cloning,
    imitation_metrics,
    load_policy_state,
    train_behavior_cloning,
)
from literature_ai.training.mappo import mappo_optimize, recompute_record_outputs, rollout_batch
from literature_ai.training.metrics import ExperimentLogger
from literature_ai.training.observability import (
    WANDB_MODES,
    environment_metadata,
    training_metadata,
)
from literature_ai.training.parallel import GameSpec, ParallelCollector
from literature_ai.training.persistence import RemoteBackup
from literature_ai.training.policy_batch import RolloutBatch
from literature_ai.training.population import (
    OpponentPopulation,
    OpponentSpec,
    default_self_play_population,
)
from literature_ai.training.precision import resolve_precision
from literature_ai.training.production import ProductionConfig
from literature_ai.training.profiling import StepObserver
from literature_ai.training.rewards import RewardConfig, RewardTracker
from literature_ai.training.rollout_buffer import LOG_PROB_TOLERANCE, RolloutBuffer
from literature_ai.training.rollouts import collect_policy_rollout
from literature_ai.training.self_play import (
    _apply_difficulty,
    assign_match_controllers,
    build_match_runtime,
    build_seat_agents,
    current_policy_seats,
    match_controllers,
)
from literature_ai.training.supervised import train_supervised
from literature_ai.training.value_normalization import ValueNormalizer


def _model_config(config: TrainingConfig) -> ModelConfig:
    if config.model_config_path:
        if (
            config.initialization_mode == "resume"
            and config.resume_checkpoint
            and not Path(config.model_config_path).exists()
        ):
            return ModelConfig.from_dict(
                load_training_checkpoint(config.resume_checkpoint)["modelConfig"]
            )
        return ModelConfig.load(config.model_config_path)
    return ModelConfig()


def _new_policy(config: TrainingConfig) -> tuple[TrainablePolicy, dict]:
    agents = build_seat_agents(
        config.seed,
        config.difficulty,
        _model_config(config),
        difficulty_by_seat={
            seat: config.seat_difficulty(seat) for seat in ("A1", "B1", "A2", "B2", "A3", "B3")
        },
    )
    policy = TrainablePolicy(agents["A1"].transformer, agents["A1"].actor, agents["A1"].critic)
    return policy, agents


def _load_stage_policy(
    config: TrainingConfig,
) -> tuple[TrainablePolicy, dict, dict[str, Any] | None]:
    policy, agents = _new_policy(config)
    payload = None
    if config.initialization_mode == "resume":
        if not config.resume_checkpoint:
            raise ContractError("resume mode requires resumeCheckpoint")
        payload = restore_training_checkpoint(
            config.resume_checkpoint,
            policy,
            expected_stage=config.stage,
            restore_optimizers=False,
        )
        return policy, agents, payload
    predecessor = STAGE_PREDECESSORS[config.stage]
    if config.initialization_mode == "stage_init" or (
        predecessor is not None and config.init_checkpoint
    ):
        if not config.init_checkpoint:
            raise ContractError(f"{config.stage} requires initCheckpoint from {predecessor}")
        payload = restore_training_checkpoint(
            config.init_checkpoint,
            policy,
            expected_stage=predecessor,
            restore_optimizers=False,
        )
        return policy, agents, payload
    if predecessor is not None and not config.allow_random_init:
        raise ContractError(
            f"{config.stage} cannot start from random weights without allowRandomInit"
        )
    return policy, agents, payload


def _saved_observability(payload: dict[str, Any] | None) -> dict[str, Any]:
    return ((payload or {}).get("extras") or {}).get("observability") or {}


def _open_logger(
    config: TrainingConfig,
    policy: TrainablePolicy,
    payload: dict[str, Any] | None,
    device: torch.device,
    data: dict[str, Any] | None = None,
) -> ExperimentLogger:
    """Start the run log. `payload` is the checkpoint that training starts from, if any."""
    settings = config.to_dict()
    metadata = {
        **training_metadata(settings, policy.config.to_dict()),
        **environment_metadata(device),
        "parameterCount": sum(parameter.numel() for parameter in policy.parameters()),
        **(data or {}),
    }
    if config.production != ProductionConfig():
        metadata.update(_production_metadata(config, device))
    parent = _saved_observability(payload).get("runId")
    if payload is not None:
        metadata.update(
            {
                "resume.parentRunId": parent,
                "resume.step": payload.get("step"),
                "resume.epoch": payload.get("epoch"),
                "resume.checkpoint": Path(
                    config.resume_checkpoint or config.init_checkpoint or ""
                ).name,
            }
        )
    return ExperimentLogger(
        config.log_dir,
        settings,
        observability=config.observability,
        metadata=metadata,
        device=device,
        parent_run_id=parent if config.initialization_mode == "resume" else None,
    )


def _production_metadata(config: TrainingConfig, device: torch.device) -> dict[str, Any]:
    settings = config.production
    return {
        "precision": settings.precision,
        "precisionMode": resolve_precision(settings.precision, device),
        "gradientAccumulation": settings.gradient_accumulation,
        "effectiveBatchSize": config.batch_size * settings.gradient_accumulation,
        "maxBatchEvents": settings.max_batch_events,
        "lengthBucketing": settings.length_bucketing,
        "lrSchedule": settings.lr_schedule,
        "warmupSteps": settings.warmup_steps,
        "subsetMode": settings.subset_mode,
        "maxOptimizerSteps": settings.max_optimizer_steps,
        "timeBudgetSeconds": settings.time_budget_seconds,
        "checkpointEverySteps": config.checkpoint_every_steps,
        "checkpointEverySeconds": settings.checkpoint_every_seconds,
        "validationEveryEpochs": settings.validation_every_epochs,
        "validationEverySteps": settings.validation_every_steps,
    }


class _Backups:
    """Keeps recovery copies of the newest checkpoint and sends them to a remote store."""

    def __init__(self, config: TrainingConfig, stage: str, logger: ExperimentLogger) -> None:
        self.settings = config.production
        self.stage = stage
        self.logger = logger
        self.directory = Path(config.checkpoint_dir)
        self.latest: tuple[Path, int] | None = None
        self.remote: RemoteBackup | None = None
        if self.settings.remote_backup_backend != "none":
            self.remote = RemoteBackup(
                {
                    "kind": self.settings.remote_backup_backend,
                    "destination": self.settings.remote_backup_target,
                    "everySeconds": self.settings.remote_backup_every_seconds,
                },
                companions=self._companions,
            )

    def _companions(self) -> list[Path]:
        best = self.directory / f"{self.stage}.pt"
        snapshots = sorted(self.directory.glob("*.snapshot.pt"))
        return [best, *snapshots]

    def saved(self, path: Path, step: int) -> None:
        self.latest = (path, step)
        if self.settings.recovery_checkpoints:
            keep_recovery_checkpoint(path, self.stage, step, self.settings.recovery_checkpoints)
        if self.remote is not None:
            self.remote.offer(path, step)
            self.logger.emit("backup", self.remote.status(), step=step, record={"kind": path.name})

    def close(self) -> dict[str, Any]:
        if self.remote is None:
            return {}
        if self.latest is not None and self.remote.last_step != self.latest[1]:
            self.remote.offer(*self.latest, force=True)
        self.remote.close()
        return {"remote_backup": self.remote.summary()}


def _close_logger(
    logger: ExperimentLogger, summary: dict[str, Any], result: dict[str, Any], backups: _Backups
) -> None:
    reason = result.get("stop_reason")
    logger.close({**summary, **backups.close()}, status=reason or "finished")


def _reject_reused_games(
    payload: dict[str, Any] | None,
    validation: StreamedRecords,
) -> None:
    """Refuse to validate on games that the starting checkpoint was trained on."""
    extras = (payload or {}).get("extras") or {}
    split = extras.get("splitManifest") or extras.get("splitReport") or {}
    reused = set(split.get("trainGameIds") or []) & validation.game_ids()
    if reused:
        raise ContractError(
            f"{len(reused)} validation games were already used to train the starting checkpoint"
        )


def _resumed_extras(
    config: TrainingConfig, payload: dict[str, Any] | None, data: DataPlan
) -> dict[str, Any] | None:
    """What the checkpoint says about the run to continue, or None for a new run."""
    if payload is None or config.initialization_mode != "resume":
        return None
    check_resume(payload, config, data.fingerprints)
    return payload.get("extras") or {}


def run_supervised(config: TrainingConfig) -> dict:
    configure_runtime(config)
    data_plan = DataPlan.for_supervised(config)
    check_outputs(config, ("supervised.pt", "supervised-latest.pt"))
    device = resolve_device(config)
    policy, _agents, payload = _load_stage_policy(config)
    extras = _resumed_extras(config, payload, data_plan)
    resume_state = None
    if payload is not None and extras is not None:
        if extras.get("latestState"):
            policy.transformer.load_state_dict(extras["latestState"])
        resume_state = {
            "epoch": payload.get("epoch", payload.get("step", 0)),
            "minibatch": extras.get("minibatch", 0),
            "epoch_totals": extras.get("epochTotals"),
            "best_validation_nll": extras.get("bestValidationNll", float("inf")),
            "early_stopping_stale": extras.get("earlyStoppingStale", 0),
            "best_state": extras.get("bestState"),
            "history": extras.get("history", []),
            "global_step": _saved_observability(payload).get("globalStep"),
            "session": extras.get("session"),
        }
        if payload.get("supervisedOptimizer") is not None:
            resume_state["supervisedOptimizer"] = payload["supervisedOptimizer"]
    with data_plan.open() as data:
        _reject_reused_games(payload, data.validation)
        policy.to(device)
        with _open_logger(config, policy, payload, device, data.metadata) as logger:
            saver = _SupervisedSaver(config, policy, data, logger, resume_state)
            _restore_generators(payload, resume_state)
            try:
                result = train_supervised(
                    policy,
                    data.train,
                    data.validation,
                    config,
                    device,
                    resume_state=resume_state,
                    logger=logger,
                    save=saver,
                )
            except BaseException:
                saver.backups.close()
                raise
            saver.save_best(result)
            _close_logger(
                logger,
                {"best_validation_nll": result["best_validation_nll"]},
                result,
                saver.backups,
            )
    result["split_manifest"] = data.split_report
    return result


def _restore_generators(
    payload: dict[str, Any] | None, resume_state: dict[str, Any] | None
) -> None:
    """Continue the random numbers where the checkpoint left them, whatever ran since."""
    if resume_state is not None and payload is not None and payload.get("rng"):
        restore_rng_state(payload["rng"])


class _SupervisedSaver:
    """Writes `supervised-latest.pt` to resume from, and `supervised.pt` with the best weights."""

    def __init__(
        self,
        config: TrainingConfig,
        policy: TrainablePolicy,
        data: TrainingData,
        logger: ExperimentLogger,
        resume_state: dict[str, Any] | None,
    ) -> None:
        self.config = config
        self.policy = policy
        self.data = data
        self.logger = logger
        self.best = (resume_state or {}).get("best_validation_nll", float("inf"))
        self.backups = _Backups(config, "supervised", logger)

    def __call__(self, state: dict[str, Any]) -> None:
        history = state["history"]
        self._save("latest", "supervised-latest", state, history[-1]["nll"] if history else None)
        if state["best_validation_nll"] < self.best and state["minibatch"] == 0:
            latest = {
                name: value.detach().cpu().clone()
                for name, value in self.policy.transformer.state_dict().items()
            }
            self.save_best({**state, "latest_state": latest})
            self.policy.transformer.load_state_dict(latest)
        path = Path(self.config.checkpoint_dir) / "supervised-latest.pt"
        self.backups.saved(path, state["global_step"])

    def save_best(self, state: dict[str, Any]) -> None:
        """Also keeps the latest weights, so that this file can be resumed too."""
        self.best = state["best_validation_nll"]
        self.policy.transformer.load_state_dict(state["best_state"])
        self._save("best", "supervised", state, self.best)

    def _save(
        self, kind: str, name: str, state: dict[str, Any], validation_loss: float | None
    ) -> None:
        started = time.perf_counter()
        directory = Path(self.config.checkpoint_dir)
        path = directory / f"{name}.pt"
        step, epoch = state["global_step"], int(state["epoch"])
        extras = {
            "splitManifest": self.data.split_report,
            "datasetManifest": self.config.dataset_path,
            "dataFingerprints": self.data.fingerprints,
            "epoch": epoch,
            "minibatch": state["minibatch"],
            "epochTotals": state["epoch_totals"],
            "bestValidationNll": state["best_validation_nll"],
            "earlyStoppingStale": state["early_stopping_stale"],
            "bestState": state["best_state"],
            "history": state["history"],
            "bestCheckpoint": str(directory / "supervised.pt"),
            "latestCheckpoint": str(directory / "supervised-latest.pt"),
            "observability": self.logger.checkpoint_state(step),
        }
        if "latest_state" in state:
            extras["latestState"] = state["latest_state"]
        if "session" in state:
            extras["session"] = state["session"]
        save_training_checkpoint(
            path,
            self.policy,
            self.config,
            self.policy.config,
            step=epoch,
            policy_version=name,
            supervised_optimizer=state["optimizer"],
            extras=extras,
            rng_state=capture_rng_state(),
            resume_boundary="completed_minibatch" if state["minibatch"] else "completed_epoch",
            replace_own=True,
        )
        self.logger.checkpoint(
            path,
            kind,
            step=step,
            epoch=epoch,
            validation_loss=validation_loss,
            save_seconds=time.perf_counter() - started,
        )


def run_imitation(config: TrainingConfig) -> dict:
    configure_runtime(config)
    data_plan = DataPlan.for_imitation(config)
    if config.production.validate_imitation and data_plan.validation_path is None:
        raise ContractError("validateImitation requires validationDemonstrationPath")
    check_outputs(config, ("imitation.pt", "imitation-latest.pt"))
    device = resolve_device(config)
    policy, _agents, payload = _load_stage_policy(config)
    extras = _resumed_extras(config, payload, data_plan)
    resume_state = None
    if payload is not None and extras is not None:
        if extras.get("latestState"):
            load_policy_state(policy, extras["latestState"])
        resume_state = {
            "epoch": extras.get("epoch", payload.get("epoch", 0)),
            "minibatch": extras.get("minibatch", 0),
            "epoch_totals": extras.get("epochTotals"),
            "losses": extras.get("losses", []),
            "last_epoch_loss": extras.get("lastEpochLoss", float("nan")),
            "session": extras.get("session"),
            "selection": extras.get("selection"),
        }
        if payload.get("imitationOptimizer") is not None:
            resume_state["imitationOptimizer"] = payload["imitationOptimizer"]
    with data_plan.open() as data:
        if data.validation is not None:
            _reject_reused_games(payload, data.validation)
        policy.to(device)
        with _open_logger(config, policy, payload, device, data.metadata) as logger:
            _restore_generators(payload, resume_state)
            return _train_imitation(config, policy, data, device, resume_state, logger)


def _train_imitation(
    config: TrainingConfig,
    policy: TrainablePolicy,
    data: TrainingData,
    device: torch.device,
    resume_state: dict[str, Any] | None,
    logger: ExperimentLogger,
) -> dict:
    backups = _Backups(config, "imitation", logger)
    best = ((resume_state or {}).get("selection") or {}).get("best", float("inf"))

    def write(
        state: dict[str, Any], name: str, kind: str, extra: dict[str, Any], **metrics: Any
    ) -> Path:
        started = time.perf_counter()
        path = Path(config.checkpoint_dir) / f"{name}.pt"
        extras = {
            "datasetManifest": config.demonstration_path,
            "dataFingerprints": data.fingerprints,
            "metrics": {"mean_loss": state["mean_loss"], **metrics},
            "epoch": state["epoch"],
            "minibatch": state["minibatch"],
            "epochTotals": state["epoch_totals"],
            "losses": state["losses"],
            "lastEpochLoss": state["last_epoch_loss"],
            "splitReport": data.split_report,
            "observability": logger.checkpoint_state(state["global_step"]),
            **extra,
        }
        for key in ("session", "selection"):
            if key in state:
                extras[key] = state[key]
        save_training_checkpoint(
            path,
            policy,
            config,
            policy.config,
            step=len(state["losses"]),
            policy_version=name,
            imitation_optimizer=state["optimizer"],
            extras=extras,
            rng_state=capture_rng_state(),
            resume_boundary="completed_minibatch",
            replace_own=True,
        )
        logger.checkpoint(
            path,
            kind,
            step=state["global_step"],
            epoch=state["epoch"],
            validation_loss=metrics.get("nll"),
            save_seconds=time.perf_counter() - started,
        )
        return path

    def write_best(state: dict[str, Any]) -> None:
        nonlocal best
        selection = state["selection"]
        best = selection["best"]
        latest = _policy_state(policy)
        load_policy_state(policy, selection["best_state"])
        metrics = selection.get("best_metrics") or {}
        write(state, "imitation", "best", {"latestState": latest}, **metrics)
        load_policy_state(policy, latest)

    def save(state: dict[str, Any]) -> None:
        path = write(state, "imitation-latest", "latest", {})
        if "selection" in state and state["selection"]["best"] < best:
            write_best(state)
        backups.saved(path, state["global_step"])

    options: dict[str, Any] = {}
    if config.production.validate_imitation:
        options["validation"] = data.validation
    try:
        result = train_behavior_cloning(
            policy,
            data.train,
            config,
            device,
            resume_state=resume_state,
            logger=logger,
            save=save,
            **options,
        )
    except BaseException:
        backups.close()
        raise
    metrics: dict[str, Any] = {}
    if "selection" in result:
        write_best(result)
        metrics = dict(result["selection"].get("best_metrics") or {})
        load_policy_state(policy, result["selection"]["best_state"])
    else:
        if data.validation is not None:
            started = time.perf_counter()
            metrics = evaluate_behavior_cloning(policy, data.validation, device)
            logger.emit(
                "validation",
                {
                    **imitation_metrics(
                        metrics, result["last_epoch_loss"], len(data.validation.game_ids())
                    ),
                    "performance/validation_seconds": time.perf_counter() - started,
                },
                step=result["global_step"],
                epoch=result["epoch"],
            )
        write(result, "imitation", "latest", {}, **metrics)
    result.update(metrics)
    _close_logger(logger, {"mean_loss": result["mean_loss"], **metrics}, result, backups)
    return result


# Decisions in one pass when the behavior policy is checked, which bounds its memory use.
VERIFIED_AT_ONCE = 512
# FP32 batched rollout and PPO inference use different padding and kernel shapes.
# The original behavior record is still checked at LOG_PROB_TOLERANCE (1e-5).
RECOMPUTED_LOG_PROB_TOLERANCE = 1e-4
INITIAL_RATIO_TOLERANCE = 1e-4


def _verify_behavior_probabilities(
    policy: TrainablePolicy, records, device: torch.device, batch: RolloutBatch | None = None
) -> None:
    policy.set_eval_mode()
    with torch.no_grad():
        if batch is None:
            recomputed, _entropy, _values = recompute_record_outputs(policy, records, device)
        else:
            rows = range(len(records))
            recomputed = torch.cat(
                [
                    batch.evaluate(list(rows[start : start + VERIFIED_AT_ONCE]))[0]
                    for start in range(0, len(rows), VERIFIED_AT_ONCE)
                ]
            )
    stored = torch.tensor([record.old_log_prob for record in records], dtype=torch.float32)
    recomputed = recomputed.cpu()
    if not torch.isfinite(recomputed).all() or not torch.isfinite(stored).all():
        raise ContractError("nonfinite recomputed or stored behavior log probability")
    delta = recomputed - stored
    errors = delta.abs()
    ratios = torch.exp(delta)
    ratio_errors = (ratios - 1.0).abs()
    max_error = float(errors.max())
    max_ratio_error = float(ratio_errors.max())
    if (
        max_error > RECOMPUTED_LOG_PROB_TOLERANCE
        or max_ratio_error > INITIAL_RATIO_TOLERANCE
    ):
        details = (
            f"max_absolute_error={max_error:.8g}, "
            f"mean_absolute_error={float(errors.mean()):.8g}, "
            f"p99_absolute_error={float(torch.quantile(errors, 0.99)):.8g}, "
            f"tolerance={RECOMPUTED_LOG_PROB_TOLERANCE:.8g}, "
            f"affected_records={int((errors > RECOMPUTED_LOG_PROB_TOLERANCE).sum())}, "
            f"max_ratio_error={max_ratio_error:.8g}, "
            f"ratio_tolerance={INITIAL_RATIO_TOLERANCE:.8g}"
        )
        # Do not accept a failed PPO ratio even if the original behavior batch
        # replays exactly. Report both paths to diagnose residual actor roundoff.
        if isinstance(batch, RolloutBatch):
            worst = torch.topk(
                torch.maximum(errors, ratio_errors), min(5, len(records))
            ).indices.tolist()
            replay = batch.replay_behavior(worst)
            if replay is not None:
                details += (
                    f", exact_replay_max_error={float((replay - stored[worst]).abs().max()):.8g}"
                )
        reason = (
            "recomputed masked action log probabilities diverged from the behavior policy"
            if max_error > RECOMPUTED_LOG_PROB_TOLERANCE
            else "initial PPO probability ratios diverged from 1"
        )
        raise ContractError(f"{reason}: {details}")
    for record in records:
        if record.behavior_log_prob is None:
            raise ContractError("rollout is missing the original behavior log probability")
        if not math.isfinite(record.behavior_log_prob):
            raise ContractError("nonfinite original behavior log probability")
        if abs(record.behavior_log_prob - record.old_log_prob) > LOG_PROB_TOLERANCE:
            raise ContractError("stored behavior log probability was overwritten")
        if record.selected_index < 0 or record.selected_index >= len(record.candidates):
            raise ContractError("stored candidate ordering is invalid")
        if not bool(record.action_mask[record.selected_index]):
            raise ContractError("stored action mask marked the selected action illegal")


def _optimize_buffer(
    policy: TrainablePolicy,
    buffer: RolloutBuffer | list[RolloutBuffer],
    config: TrainingConfig,
    actor_optimizer,
    critic_optimizer,
    device: torch.device,
    observer: StepObserver | None = None,
    update: int = 0,
    normalizer: ValueNormalizer | None = None,
) -> dict[str, float]:
    """One PPO update on whole games that the same policy played."""
    buffers = buffer if isinstance(buffer, list) else [buffer]
    if len({item.policy_version for item in buffers}) != 1:
        raise ContractError("an update cannot mix games of different policy versions")
    normalizer = normalizer or ValueNormalizer()
    # Each game has its own trajectories, so nothing is carried from one to the next.
    current = [
        item
        for game in buffers
        for item in zip(
            *compute_rollout_advantages(game, config.gamma, config.gae_lambda, normalizer),
            strict=True,
        )
        if item[0].current_policy
    ]
    if not current:
        raise ContractError("MAPPO collected no current-policy decisions")
    current_records = [item[0] for item in current]
    advantages = np.asarray([item[1] for item in current], dtype=np.float64)
    returns = np.asarray([item[2] for item in current], dtype=np.float64)
    if not np.isfinite(advantages).all() or not np.isfinite(returns).all():
        raise ContractError("nonfinite advantages or returns")
    # Verification and all PPO epochs use the exact rollout inputs when available.
    policy.set_train_mode(config.freeze_belief_encoder)
    try:
        batch = rollout_batch(policy, current_records, device)
        _verify_behavior_probabilities(policy, current_records, device, batch)
        normalizer.update(returns)
        stats = mappo_optimize(
            policy,
            current_records,
            torch.tensor(normalize_advantages(advantages), dtype=torch.float32, device=device),
            torch.tensor(normalizer.normalize(returns), dtype=torch.float32, device=device),
            config,
            actor_optimizer,
            critic_optimizer,
            device,
            observer,
            update,
            batch,
        )
    finally:
        # The representations are valid only for this update, and must not be
        # retained by completed game buffers or checkpoints.
        for record in current_records:
            if getattr(record, "rollout_encoding", None) is not None:
                record.rollout_encoding = None
    return {
        **stats,
        "return_mean": float(returns.mean()),
        "return_std": float(returns.std()),
        "advantage_std": float(advantages.std()),
        "value_center": normalizer.center,
        "value_spread": normalizer.spread,
    }


UPDATE_STATS = ("return_mean", "return_std", "advantage_std", "value_center", "value_spread")


def _value_normalizer(config: TrainingConfig, payload: dict[str, Any] | None) -> ValueNormalizer:
    normalizer = ValueNormalizer(config.value_normalization, config.value_scale)
    # The critic of an earlier stage was never trained, so it has no scale to keep.
    if payload is not None and payload["stage"] in RL_STAGES:
        saved = (payload.get("extras") or {}).get("valueNormalization")
        normalizer.restore(saved or ValueNormalizer().state())
    return normalizer


def _open_collector(config: TrainingConfig, needed: bool = False) -> ParallelCollector | None:
    """None when one game at a time is enough, which keeps the original path."""
    if config.games_per_update == 1 and not needed:
        return None
    return ParallelCollector(
        config.parallel_environments, config.bridge_workers, config.max_transitions_per_game
    )


@contextmanager
def _explain_out_of_memory() -> Iterator[None]:
    try:
        yield
    except torch.cuda.OutOfMemoryError as error:
        raise ContractError(
            "the GPU ran out of memory; lower batchSize or gamesPerUpdate. "
            "The last saved checkpoint is intact"
        ) from error


def _check_truncation(progress: _Progress, warned: bool) -> bool:
    """Say once when many games are cut, because then most rewards are never seen."""
    if warned or progress.games < 5 or progress.truncated <= 0.2 * progress.games:
        return warned
    print(
        f"warning: {progress.truncated} of {progress.games} games were cut before their end; "
        "check maxTransitionsPerGame and maxDecisions",
        file=sys.stderr,
    )
    return True


def _update_metrics(
    config: TrainingConfig,
    buffers: list[RolloutBuffer],
    stats: dict[str, float],
    observer: StepObserver,
    update: int,
    completed: int,
    truncated: int,
    timings: tuple[float, float, float],
    collector: ParallelCollector | None = None,
) -> dict[str, float]:
    """One update: optimizer figures averaged over its minibatches, and its games."""
    started, rolled_out, optimized = timings
    games = len(buffers)
    seconds = max(rolled_out - started, 1e-9)
    lengths = [buffer.transition_count for buffer in buffers]
    difficulties = [rating for item in buffers for rating in item.match_difficulties.values()]
    retained = [share for buffer in buffers for share in buffer.memory_retention.values()]
    totals = [
        {seat: sum(row[seat] for row in buffer.transition_rewards) for seat in SEAT_IDS}
        for buffer in buffers
    ]
    learned = [
        total[seat]
        for buffer, total in zip(buffers, totals, strict=True)
        for seat in {record.seat_id for record in buffer.current_policy_records()}
    ]
    metrics = {
        **observer.collect(),
        "mappo/update": update,
        **{f"mappo/{name}": stats[name] for name in UPDATE_STATS},
        "mappo/games": games,
        "mappo/transitions": sum(lengths),
        "mappo/truncation_rate": sum(buffer.truncated for buffer in buffers) / games,
        "mappo/game_length_mean": sum(lengths) / games,
        "mappo/game_length_max": max(lengths),
        "mappo/mean_episode_reward": sum(learned) / len(learned),
        "mappo/team_reward_a": sum(total["A1"] for total in totals) / games,
        "mappo/team_reward_b": sum(total["B1"] for total in totals) / games,
        "mappo/decisions": sum(len(buffer.current_policy_records()) for buffer in buffers),
        "mappo/completed_games": completed,
        "mappo/truncated_games": truncated,
        "mappo/timeouts": sum(buffer.timeout_count for buffer in buffers),
        "mappo/illegal_actions": sum(buffer.illegal_action_count for buffer in buffers),
        "mappo/memory_retention": sum(retained) / max(len(retained), 1),
        "mappo/environments": 1 if collector is None else collector.environments,
        "mappo/actor_learning_rate": config.actor_lr(),
        "mappo/critic_learning_rate": config.critic_lr(),
        "performance/rollout_seconds": rolled_out - started,
        "performance/update_seconds": optimized - rolled_out,
        "performance/decisions_per_second": sum(len(item.records) for item in buffers) / seconds,
        "performance/transitions_per_second": sum(lengths) / seconds,
        "performance/games_per_minute": 60 * games / max(optimized - started, 1e-9),
    }
    if collector is not None:
        metrics["mappo/inference_batch_size"] = collector.stats.mean_batch
        metrics["performance/bridge_seconds"] = collector.stats.bridge_seconds
        metrics["performance/inference_seconds"] = collector.stats.inference_seconds
    if difficulties:
        metrics["mappo/difficulty_mean"] = sum(difficulties) / len(difficulties)
        metrics["mappo/difficulty_min"] = min(difficulties)
        metrics["mappo/difficulty_max"] = max(difficulties)
    return metrics


class _SelfPlayTally:
    """Running totals over the games of one self-play run."""

    def __init__(self) -> None:
        self.completed = 0
        self.truncated = 0
        self.wins = 0
        self.decided = 0
        self.opponents = {"current": 0, "random": 0, "checkpoint": 0, "heuristic": 0}

    def add(self, buffer: RolloutBuffer, assignment: dict[str, OpponentSpec]) -> None:
        self.completed += int(buffer.terminated)
        self.truncated += int(buffer.truncated)
        for spec in assignment.values():
            self.opponents[spec.kind] += 1
        teams = {team_of(seat) for seat, spec in assignment.items() if spec.kind == "current"}
        # With the current policy on both teams, one side always wins, so such a
        # game says nothing about strength.
        if buffer.terminated and buffer.winning_team_id and len(teams) == 1:
            self.decided += 1
            self.wins += int(buffer.winning_team_id in teams)

    def metrics(self, population: OpponentPopulation) -> dict[str, float]:
        metrics: dict[str, float] = {
            "self_play/decided_games": self.decided,
            "self_play/population_size": len(population.members),
            "self_play/population_checkpoints": sum(
                member.kind == "checkpoint" for member in population.members
            ),
            **{f"self_play/opponents_{kind}": n for kind, n in self.opponents.items()},
        }
        if self.decided:
            metrics["self_play/win_rate"] = self.wins / self.decided
        return metrics


def _rl_deadline(config: TrainingConfig, started: float) -> float:
    deadline = started + config.wall_clock_seconds
    settings = config.production
    if settings.time_budget_seconds is not None:
        budget = settings.time_budget_seconds - settings.stop_margin_seconds
        deadline = min(deadline, started + budget)
    return deadline


@dataclass
class _Progress:
    """How far the update budget of a reinforcement learning run has been used."""

    start: int
    target: int
    games: int = 0
    completed: int = 0
    truncated: int = 0

    @classmethod
    def plan(cls, config: TrainingConfig, payload: dict[str, Any] | None) -> _Progress:
        """A stopped run continues to its own target. A finished one gets a new budget."""
        if payload is None or config.initialization_mode != "resume":
            return cls(0, config.max_updates)
        start = int(payload["step"])
        saved = (payload.get("extras") or {}).get("progress") or {}
        unfinished = start < saved.get("target", 0) and saved["games"] < config.max_games
        if unfinished and payload["trainingConfig"]["maxUpdates"] == config.max_updates:
            counts = {name: saved[name] for name in ("games", "completed", "truncated")}
            return cls(start, saved["target"], **counts)
        return cls(start, start + config.max_updates)

    def count(self, buffer: RolloutBuffer) -> None:
        self.games += 1
        self.completed += int(buffer.terminated)
        self.truncated += int(buffer.truncated)

    def state(self) -> dict[str, int]:
        return {name: value for name, value in vars(self).items() if name != "start"}


def _check_rl_settings(config: TrainingConfig, payload: dict[str, Any] | None) -> None:
    """Refuse settings that these stages would ignore, and a resume that changes the run."""
    settings = config.production
    if (
        settings.lr_schedule != "constant"
        or settings.warmup_steps
        or settings.precision != "fp32"
        or settings.accumulates
    ):
        raise ContractError(
            f"{config.stage} supports only fp32, a constant learning rate and no accumulation"
        )
    if config.stage != "self_play" and config.opponent_population:
        raise ContractError(
            f"{config.stage} plays only against itself; opponentPopulation needs self_play"
        )
    if payload is not None and config.initialization_mode == "resume":
        check_resume(payload, config, {})


def _rl_optimizers(
    policy: TrainablePolicy, config: TrainingConfig
) -> tuple[torch.optim.Optimizer, torch.optim.Optimizer]:
    groups: list[Any] = list(policy.actor.parameters())
    if not config.freeze_belief_encoder:
        groups = [
            {"params": groups},
            {"params": list(policy.transformer.parameters()), "lr": config.encoder_lr()},
        ]
    return (
        build_optimizer(groups, config, learning_rate=config.actor_lr()),
        build_optimizer(policy.critic.parameters(), config, learning_rate=config.critic_lr()),
    )


@contextmanager
def _stop_between_updates() -> Iterator[Callable[[], bool]]:
    """Hold back an interrupt until the update is complete. A second one stops at once."""
    asked = False

    def interrupt(_number: int, _frame: Any) -> None:
        nonlocal asked
        if asked:
            raise KeyboardInterrupt
        asked = True
        print("stopping after this update; interrupt again to stop at once", file=sys.stderr)

    previous = {}
    if threading.current_thread() is threading.main_thread():
        for number in (signal.SIGINT, signal.SIGTERM):
            previous[number] = signal.signal(number, interrupt)
    try:
        yield lambda: asked
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def _games_of(config: TrainingConfig, update: int, progress: _Progress) -> range:
    """Numbers of the games in an update. A game keeps its number and seed when it is replayed."""
    first = update * config.games_per_update
    return range(first, first + min(config.games_per_update, config.max_games - progress.games))


def _timed_save(config: TrainingConfig, last: float) -> bool:
    every = config.production.checkpoint_every_seconds
    return every is not None and time.monotonic() - last >= every


def run_mappo(config: TrainingConfig, resume_path: str | None = None) -> dict:
    if resume_path:
        config = TrainingConfig.from_dict(
            {
                **config.to_dict(),
                "initializationMode": "resume",
                "resumeCheckpoint": resume_path,
            }
        )
    configure_runtime(config)
    device = resolve_device(config)
    policy, agents, payload = _load_stage_policy(config)
    _check_rl_settings(config, payload)
    policy.to(device)
    # Freeze before the first rollout. PyTorch rounds differently when the encoder could
    # still need gradients, so a resumed run would not repeat the original one.
    policy.set_train_mode(config.freeze_belief_encoder)
    actor_optimizer, critic_optimizer = _rl_optimizers(policy, config)
    difficulty_sampler = DifficultySampler(random.Random(config.seed + 50_000))
    if payload is not None and config.initialization_mode == "resume":
        restore_training_checkpoint(
            config.resume_checkpoint or "",
            policy,
            actor_optimizer,
            critic_optimizer,
            expected_stage=config.stage,
        )
        extras = payload.get("extras") or {}
        if extras.get("difficultySampler"):
            difficulty_sampler.restore(extras["difficultySampler"])
    normalizer = _value_normalizer(config, payload)
    progress = _Progress.plan(config, payload)
    started = time.time()
    deadline = _rl_deadline(config, started)
    frequency = config.checkpoint_frequency
    planned = range(progress.start + 1, progress.target + 1)
    check_outputs(
        config,
        [
            "mappo.pt",
            "mappo-latest.pt",
            *(f"mappo-{n}.pt" for n in planned if n % frequency == 0),
        ],
    )
    tracker = RewardTracker(RewardConfig.load(config.reward_config))
    updates: list[dict[str, float]] = []
    stop_reason: str | None = None
    logger = _open_logger(config, policy, payload, device)
    observer = StepObserver(
        logger,
        device,
        start_step=int(_saved_observability(payload).get("globalStep") or 0)
        if config.initialization_mode == "resume"
        else 0,
        automatic=False,
    )
    # What the next update starts from. A checkpoint stores this, not what a
    # discarded rollout has drawn since.
    boundary = difficulty_sampler.state()

    def save(path: Path, kind: str, version: str, replace_own: bool = False) -> None:
        save_started = time.perf_counter()
        save_training_checkpoint(
            path,
            policy,
            config,
            policy.config,
            step=progress.start + len(updates),
            policy_version=version,
            actor_optimizer=actor_optimizer,
            critic_optimizer=critic_optimizer,
            rng_state=capture_rng_state(),
            extras={
                "difficultySampler": boundary,
                "progress": progress.state(),
                "valueNormalization": normalizer.state(),
                "observability": logger.checkpoint_state(observer.step),
            },
            replace_own=replace_own,
        )
        logger.checkpoint(
            path, kind, step=observer.step, save_seconds=time.perf_counter() - save_started
        )

    directory = Path(config.checkpoint_dir)
    collector = _open_collector(config)
    env = LiteratureAECEnv(config.max_transitions_per_game) if collector is None else None
    warned = False
    try:
        backups = _Backups(config, "mappo", logger)
        last_save = time.monotonic()
        with _stop_between_updates() as interrupted, _explain_out_of_memory():
            for update in range(progress.start, progress.target):
                if progress.games >= config.max_games:
                    stop_reason = "game_budget"
                    break
                if time.time() > deadline:
                    stop_reason = "time_budget"
                    break
                update_started = time.perf_counter()
                buffers: list[RolloutBuffer] | None
                if collector is None:
                    difficulties = assign_match_difficulties(config, {}, difficulty_sampler)
                    for seat, agent in agents.items():
                        _apply_difficulty(agent, difficulties[seat])
                    buffer = collect_policy_rollout(
                        env,
                        agents,
                        policy,
                        tracker,
                        config,
                        policy_version=f"mappo-{update}",
                        rng=random.Random(config.seed + update),
                        device=device,
                        seed=config.seed + update,
                        deadline=deadline,
                    )
                    buffers = None if buffer.boundary_reason == "wall_clock" else [buffer]
                else:
                    specs = [
                        GameSpec(
                            seed=config.seed + game,
                            game_id=f"train-{game}",
                            ratings=assign_match_difficulties(config, {}, difficulty_sampler),
                        )
                        for game in _games_of(config, update, progress)
                    ]
                    buffers = collector.collect(
                        specs, policy, config, f"mappo-{update}", device, deadline
                    )
                if buffers is None:
                    # A resumed run plays these games again from the start.
                    stop_reason = "time_budget"
                    break
                rolled_out = time.perf_counter()
                observer.restart_clock()
                stats = _optimize_buffer(
                    policy,
                    buffers,
                    config,
                    actor_optimizer,
                    critic_optimizer,
                    device,
                    observer,
                    update,
                    normalizer,
                )
                updates.append(stats)
                for buffer in buffers:
                    progress.count(buffer)
                warned = _check_truncation(progress, warned)
                boundary = difficulty_sampler.state()
                timings = (update_started, rolled_out, time.perf_counter())
                logger.emit(
                    "update",
                    _update_metrics(
                        config,
                        buffers,
                        stats,
                        observer,
                        update,
                        progress.completed,
                        progress.truncated,
                        timings,
                        collector,
                    ),
                    step=observer.step,
                    record={
                        "update": update,
                        **stats,
                        "games": len(buffers),
                        "decisions": sum(len(item.current_policy_records()) for item in buffers),
                        "completed_matches": progress.completed,
                        "truncated_matches": progress.truncated,
                        "boundary_reason": buffers[-1].boundary_reason,
                        "throughput_decisions_per_second": sum(
                            len(item.records) for item in buffers
                        )
                        / max(time.time() - started, 1e-6),
                    },
                )
                if (update + 1) % frequency == 0 or _timed_save(config, last_save):
                    last_save = time.monotonic()
                    periodic_path = directory / f"mappo-{update + 1}.pt"
                    save(periodic_path, "periodic", f"mappo-{update + 1}")
                    backups.saved(periodic_path, update + 1)
                    prune_checkpoints(
                        config.checkpoint_dir,
                        config.max_retained_checkpoints,
                        pattern="mappo-[0-9]*.pt",
                    )
                if interrupted():
                    latest_path = directory / "mappo-latest.pt"
                    save(latest_path, "interrupted", "mappo-interrupted", replace_own=True)
                    backups.saved(latest_path, update + 1)
                    raise KeyboardInterrupt
        final_path = directory / "mappo.pt"
        save(final_path, "latest", "mappo")
        backups.latest = (final_path, progress.start + len(updates))
        logger.close(
            {
                "updates": len(updates),
                "completed": progress.completed,
                "truncated": progress.truncated,
                **backups.close(),
            },
            status=stop_reason or "finished",
        )
    except KeyboardInterrupt:
        # Nothing is saved here: the weights can be in the middle of an update.
        backups.close()
        raise
    finally:
        logger.__exit__(*sys.exc_info())
        for source in (env, collector):
            if source is not None:
                source.close()
    result = {
        "updates": updates,
        "completed": progress.completed,
        "truncated": progress.truncated,
    }
    return result if stop_reason is None else {**result, "stop_reason": stop_reason}


def _relocate_snapshots(population: OpponentPopulation, beside: Path) -> None:
    """Find policy snapshots next to a checkpoint that was moved to another machine."""
    folders = [beside, beside.parent] if beside.name == "recovery" else [beside]
    for member in population.members:
        if not member.checkpoint or Path(member.checkpoint).exists():
            continue
        name = Path(member.checkpoint.replace("\\", "/")).name
        found = next((folder / name for folder in folders if (folder / name).exists()), None)
        if found is None:
            raise ContractError(f"referenced policy snapshot is missing: {name}")
        member.checkpoint = str(found)


def _assignment_with_learners(
    population: OpponentPopulation, game: int, rng: random.Random
) -> dict[str, OpponentSpec]:
    for attempt in range(16):
        assignment = assign_match_controllers(population, game + attempt, game, rng)
        if current_policy_seats(assignment):
            return assignment
    raise ContractError("self-play drew no current-policy seat; raise the weight of `current`")


def run_self_play(config: TrainingConfig) -> dict:
    configure_runtime(config)
    check_outputs(config, ("self_play.pt", "self_play-latest.pt"))
    device = resolve_device(config)
    policy, agents, payload = _load_stage_policy(config)
    _check_rl_settings(config, payload)
    policy.to(device)
    # Freeze before the first rollout. PyTorch rounds differently when the encoder could
    # still need gradients, so a resumed run would not repeat the original one.
    policy.set_train_mode(config.freeze_belief_encoder)
    tracker = RewardTracker(RewardConfig.load(config.reward_config))
    curriculum = CurriculumScheduler(CurriculumConfig.load(config.curriculum_config))
    population = (
        OpponentPopulation.load(config.opponent_population)
        if config.opponent_population
        else default_self_play_population()
    )
    extras = (payload or {}).get("extras") or {}
    if extras.get("populationState"):
        population = OpponentPopulation.from_state(extras["populationState"])
    elif payload and payload.get("population"):
        stored = payload["population"]
        if isinstance(stored, dict):
            population = OpponentPopulation.from_state(stored)
        else:
            population = OpponentPopulation.from_state({"members": stored})
    if payload is not None and config.initialization_mode == "resume":
        _relocate_snapshots(population, Path(str(config.resume_checkpoint)).parent)
    if payload and payload.get("curriculumState"):
        curriculum.restore(payload["curriculumState"])
    actor_optimizer, critic_optimizer = _rl_optimizers(policy, config)
    progress = _Progress.plan(config, payload)
    snapshot_counter = int(extras.get("snapshotCounter", 0))
    difficulty_sampler = DifficultySampler(random.Random(config.seed + 50_000))
    opponent_rng = random.Random(config.seed + 70_000)
    if payload is not None and config.initialization_mode == "resume":
        restore_training_checkpoint(
            config.resume_checkpoint or "",
            policy,
            actor_optimizer,
            critic_optimizer,
            expected_stage=config.stage,
        )
        if extras.get("difficultySampler"):
            difficulty_sampler.restore(extras["difficultySampler"])
        if extras.get("opponentRng"):
            opponent_rng.setstate(extras["opponentRng"])
    started = time.time()
    deadline = _rl_deadline(config, started)
    updates: list[dict[str, Any]] = []
    stop_reason: str | None = None
    frozen_cache = PolicyCache(config.policy_cache_capacity)
    streams = seat_rng_streams(config.seed)
    if payload is not None and config.initialization_mode == "resume" and payload.get("rng"):
        seat_state = payload["rng"].get("seats")
        if isinstance(seat_state, dict):
            for seat, state in seat_state.items():
                if seat in streams:
                    streams[seat].restore(state)
    seat_rngs = {seat: stream.python for seat, stream in streams.items()}
    normalizer = _value_normalizer(config, payload)
    tally = _SelfPlayTally()
    if progress.games:
        saved_tally = dict(extras.get("tally") or {})
        tally.opponents.update(saved_tally.pop("opponents", {}))
        vars(tally).update(saved_tally)
    logger = _open_logger(config, policy, payload, device)
    observer = StepObserver(
        logger,
        device,
        start_step=int(_saved_observability(payload).get("globalStep") or 0)
        if config.initialization_mode == "resume"
        else 0,
        automatic=False,
    )

    def current_state() -> dict[str, Any]:
        return {
            "extras": {
                "population": population.state()["members"],
                "populationState": population.state(),
                "curriculumState": curriculum.state(),
                "snapshotCounter": snapshot_counter,
                "difficultySampler": difficulty_sampler.state(),
                "opponentRng": opponent_rng.getstate(),
                "progress": progress.state(),
                "tally": {**vars(tally), "opponents": dict(tally.opponents)},
            },
            "rng": capture_rng_state(streams),
        }

    # What the next update starts from. A checkpoint stores this, not what a
    # discarded rollout has drawn since.
    boundary = current_state()

    def write_state(path: Path, version: str, replace_own: bool = False) -> None:
        save_training_checkpoint(
            path,
            policy,
            config,
            policy.config,
            step=progress.start + len(updates),
            policy_version=version,
            actor_optimizer=actor_optimizer,
            critic_optimizer=critic_optimizer,
            extras={
                **boundary["extras"],
                "valueNormalization": normalizer.state(),
                "observability": logger.checkpoint_state(observer.step),
            },
            rng_state=boundary["rng"],
            replace_own=replace_own,
        )

    backups = _Backups(config, "self_play", logger)
    last_save = time.monotonic()
    latest_path = Path(config.checkpoint_dir) / "self_play-latest.pt"

    def save_latest() -> None:
        nonlocal last_save
        save_started = time.perf_counter()
        write_state(latest_path, "self-play-latest", replace_own=True)
        logger.checkpoint(
            latest_path,
            "periodic",
            step=observer.step,
            save_seconds=time.perf_counter() - save_started,
        )
        backups.saved(latest_path, progress.start + len(updates))
        last_save = time.monotonic()

    # The engine process plays heuristic opponents, and only the collector asks it to.
    collector = _open_collector(
        config, needed=any(member.kind == "heuristic" for member in population.members)
    )
    env = LiteratureAECEnv(config.max_transitions_per_game) if collector is None else None
    warned = False
    saved_update = -1
    try:
        with _stop_between_updates() as interrupted, _explain_out_of_memory():
            for update in range(progress.start, progress.target):
                if progress.games >= config.max_games:
                    stop_reason = "game_budget"
                    break
                if time.time() > deadline:
                    stop_reason = "time_budget"
                    break
                mode = curriculum.next_mode(random.Random(config.seed + update).random())
                buffer = None
                difficulties = {}
                controlled = set()
                assignment = {}
                assignments: list[dict[str, OpponentSpec]] = []
                buffers: list[RolloutBuffer] = []
                update_started = time.perf_counter()
                if collector is not None:
                    frozen_cache.unpin_all()
                    specs = []
                    for game in _games_of(config, update, progress):
                        assignment = _assignment_with_learners(population, game, opponent_rng)
                        difficulties = assign_match_difficulties(
                            config, assignment, difficulty_sampler
                        )
                        controllers, scripts = match_controllers(
                            assignment, difficulties, policy, frozen_cache, device
                        )
                        controlled = current_policy_seats(assignment)
                        assignments.append(assignment)
                        specs.append(
                            GameSpec(
                                seed=config.seed + game,
                                game_id=f"train-{game}",
                                ratings=difficulties,
                                controllers=controllers,
                                scripts=scripts,
                                learners=frozenset(controlled),
                            )
                        )
                    collected = collector.collect(
                        specs, policy, config, f"self-play-{update}", device, deadline
                    )
                    if collected is None:
                        # A resumed run plays these games again from the start.
                        stop_reason = "time_budget"
                        break
                    buffers = collected
                for attempt in range(16 if collector is None else 0):
                    assignment = assign_match_controllers(
                        population,
                        update + attempt,
                        rotation=update,
                        rng=opponent_rng,
                    )
                    if not any(spec.kind == "current" for spec in assignment.values()):
                        continue
                    difficulties = assign_match_difficulties(config, assignment, difficulty_sampler)
                    match_agents, controllers, controlled = build_match_runtime(
                        assignment,
                        policy,
                        agents,
                        config,
                        device,
                        frozen_cache,
                        seat_rngs,
                        difficulties=difficulties,
                    )
                    candidate = collect_policy_rollout(
                        env,
                        match_agents,
                        policy,
                        tracker,
                        config,
                        policy_version=f"self-play-{update}",
                        rng=random.Random(config.seed + update + attempt),
                        device=device,
                        current_policy_seats=controlled,
                        seed=config.seed + update,
                        controllers=controllers or None,
                        seat_rngs=seat_rngs,
                        deadline=deadline,
                    )
                    if candidate.boundary_reason == "wall_clock":
                        # A resumed run plays this game again from the start.
                        stop_reason = "time_budget"
                        break
                    if candidate.current_policy_records():
                        buffer = candidate
                        break
                if stop_reason is not None:
                    break
                if buffer is not None:
                    buffers, assignments = [buffer], [assignment]
                if not any(item.current_policy_records() for item in buffers):
                    raise ContractError("self-play collected no current-policy decisions")
                rolled_out = time.perf_counter()
                observer.restart_clock()
                stats = _optimize_buffer(
                    policy,
                    buffers,
                    config,
                    actor_optimizer,
                    critic_optimizer,
                    device,
                    observer,
                    update,
                    normalizer,
                )
                updates.append(
                    {
                        **stats,
                        "mode": mode,
                        "games": len(buffers),
                        # Of the last game in the update.
                        "current_seats": sorted(controlled),
                        "difficulties": dict(difficulties),
                    }
                )
                for item, seats in zip(buffers, assignments, strict=True):
                    progress.count(item)
                    tally.add(item, seats)
                warned = _check_truncation(progress, warned)
                timings = (update_started, rolled_out, time.perf_counter())
                logger.emit(
                    "update",
                    {
                        **_update_metrics(
                            config,
                            buffers,
                            stats,
                            observer,
                            update,
                            tally.completed,
                            tally.truncated,
                            timings,
                            collector,
                        ),
                        **tally.metrics(population),
                        "self_play/policy_version": update,
                        "self_play/current_seats": sum(
                            len(current_policy_seats(seats)) for seats in assignments
                        )
                        / len(assignments),
                        "self_play/snapshots": snapshot_counter,
                    },
                    step=observer.step,
                    record={"update": update, "mode": mode, **stats},
                )
                frozen_cache.unpin_all()
                if (update + 1) % population.snapshot_frequency == 0:
                    snapshot_counter += 1
                    snapshot_path = (
                        Path(config.checkpoint_dir) / f"snapshot-{snapshot_counter}.snapshot.pt"
                    )
                    while snapshot_path.exists():
                        snapshot_counter += 1
                        snapshot_path = (
                            Path(config.checkpoint_dir) / f"snapshot-{snapshot_counter}.snapshot.pt"
                        )
                    save_training_checkpoint(
                        snapshot_path,
                        policy,
                        TrainingConfig.from_dict({**config.to_dict(), "allowOverwrite": False}),
                        policy.config,
                        step=update + 1,
                        policy_version=f"snapshot-{snapshot_counter}",
                        resume_boundary="historical_snapshot",
                    )
                    snapshot_policy_checkpoint(snapshot_path, snapshot_path)
                    logger.checkpoint(snapshot_path, "snapshot", step=observer.step)
                    population.register_snapshot(
                        f"snapshot-{snapshot_counter}",
                        str(snapshot_path),
                        f"snapshot-{snapshot_counter}",
                    )
                boundary = current_state()
                every = config.checkpoint_every_steps
                if (every is not None and (update + 1) % every == 0) or _timed_save(
                    config, last_save
                ):
                    save_latest()
                    saved_update = update
                if interrupted():
                    if saved_update != update:
                        save_latest()
                    raise KeyboardInterrupt
        save_started = time.perf_counter()
        final_path = Path(config.checkpoint_dir) / "self_play.pt"
        write_state(final_path, "self-play")
        logger.checkpoint(
            final_path,
            "latest",
            step=observer.step,
            save_seconds=time.perf_counter() - save_started,
        )
        population.save(Path(config.checkpoint_dir) / "population.json")
        backups.latest = (final_path, progress.start + len(updates))
        logger.close({"updates": len(updates), **backups.close()}, status=stop_reason or "finished")
    except KeyboardInterrupt:
        # Nothing is saved here: the weights can be in the middle of an update.
        backups.close()
        raise
    finally:
        logger.__exit__(*sys.exc_info())
        for source in (env, collector):
            if source is not None:
                source.close()
    result = {"updates": updates, "population": population.state()}
    return result if stop_reason is None else {**result, "stop_reason": stop_reason}


def run_joint_finetuning(config: TrainingConfig) -> dict:
    if config.freeze_belief_encoder or not config.joint_encoder_training:
        raise ContractError(
            "joint fine-tuning requires jointEncoderTraining and an unfrozen encoder"
        )
    return run_mappo(config)


def _apply_settings(base: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    """Merge overrides into a config. `production.KEY` changes one production setting."""
    merged = dict(base)
    production = dict(base.get("production") or {})
    for name, value in settings.items():
        if name.startswith("production."):
            production[name.removeprefix("production.")] = value
        elif name == "production":
            production = dict(value or {})
        else:
            merged[name] = value
    if production or "production" in merged:
        merged["production"] = production
    return merged


def _relocated(saved: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    """Move a validation path along when it was the same dataset as the training path."""
    changes = dict(settings)
    for train, validation in (
        ("datasetPath", "validationDatasetPath"),
        ("demonstrationPath", "validationDemonstrationPath"),
    ):
        if train in changes and saved.get(train) and saved.get(validation) == saved.get(train):
            changes.setdefault(validation, changes[train])
    return changes


def _stop_status(result: dict[str, Any]) -> dict[str, Any]:
    return {"status": result["stop_reason"]} if "stop_reason" in result else {}


def resume(
    checkpoint: str,
    observability: dict[str, Any] | None = None,
    overrides: dict[str, Any] | None = None,
    stage: str | None = None,
) -> dict:
    if Path(checkpoint).is_dir():
        if stage is None:
            raise ContractError("resuming from a directory needs --stage")
        checkpoint = str(latest_recovery_checkpoint(checkpoint, stage))
    payload = load_training_checkpoint(checkpoint)
    if payload.get("immutableSnapshot"):
        raise ContractError("a historical policy snapshot cannot resume training")
    saved = payload["trainingConfig"]
    config = TrainingConfig.from_dict(
        {
            **_apply_settings(saved, _relocated(saved, overrides or {})),
            "initializationMode": "resume",
            "resumeCheckpoint": checkpoint,
            "allowOverwrite": True,
            "observability": {
                **(payload["trainingConfig"].get("observability") or {}),
                **(observability or {}),
            },
        }
    )
    if config.stage in {"mappo", "joint_finetuning"}:
        result = run_mappo(config, resume_path=checkpoint)
        return {
            "step": payload["step"],
            "policyVersion": payload["policyVersion"],
            "resumeBoundary": payload["resumeBoundary"],
            "updates": len(result["updates"]),
            **_stop_status(result),
        }
    if config.stage == "self_play":
        result = run_self_play(config)
        return {
            "step": payload["step"],
            "policyVersion": payload["policyVersion"],
            "resumeBoundary": payload["resumeBoundary"],
            "updates": len(result["updates"]),
            **_stop_status(result),
        }
    if config.stage == "supervised":
        result = run_supervised(config)
        return {
            "step": payload["step"],
            "policyVersion": payload["policyVersion"],
            "resumeBoundary": payload["resumeBoundary"],
            "best_validation_nll": result["best_validation_nll"],
            "epoch": result["epoch"],
            **_stop_status(result),
        }
    if config.stage == "imitation":
        result = run_imitation(config)
        return {
            "step": payload["step"],
            "policyVersion": payload["policyVersion"],
            "resumeBoundary": payload["resumeBoundary"],
            "mean_loss": result["mean_loss"],
            "epoch": result["epoch"],
            **_stop_status(result),
        }
    raise ContractError(f"unsupported resume stage: {config.stage}")


def _parse_setting(text: str) -> tuple[str, Any]:
    name, separator, value = text.partition("=")
    if not separator or not name:
        raise ContractError("--set expects KEY=VALUE")
    if name in {"stage", "observability", "initializationMode", "resumeCheckpoint"}:
        raise ContractError(f"--set cannot change {name}")
    try:
        return name, json.loads(value)
    except json.JSONDecodeError:
        return name, value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Literature AI training runner")
    parser.add_argument(
        "--stage",
        choices=["supervised", "imitation", "mappo", "self_play", "joint_finetuning"],
    )
    parser.add_argument("--config", default="configs/training/smoke.json")
    parser.add_argument("--resume", help="a checkpoint, or with --stage a checkpoint directory")
    parser.add_argument("--device", choices=["cpu", "cuda"], help="override the config")
    parser.add_argument("--wandb", choices=WANDB_MODES, help="override observability.wandbMode")
    parser.add_argument("--run-name", help="override observability.runName")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override one config field or production.KEY, as JSON or text; also with --resume",
    )
    args = parser.parse_args(argv)
    settings = dict(_parse_setting(text) for text in args.set)
    if args.device:
        settings["device"] = args.device
    tracking = {
        key: value
        for key, value in (("wandbMode", args.wandb), ("runName", args.run_name))
        if value is not None
    }
    if args.resume:
        print(json.dumps(resume(args.resume, tracking, settings, args.stage)))
        return 0
    if not args.stage:
        raise ContractError("explicit --stage is required")
    # Overrides apply before validation, so that a CUDA config can run with --device cpu.
    supplied = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if not isinstance(supplied, dict):
        raise ContractError("training configuration must be an object")
    config = TrainingConfig.from_dict(
        {
            **_apply_settings(supplied, settings),
            "stage": args.stage,
            "observability": {**(supplied.get("observability") or {}), **tracking},
        }
    )
    if args.stage == "supervised":
        result = run_supervised(config)
        print(
            json.dumps(
                {"best_validation_nll": result["best_validation_nll"], **_stop_status(result)}
            )
        )
        return 0
    if args.stage == "imitation":
        result = run_imitation(config)
        print(json.dumps({"mean_loss": result["mean_loss"], **_stop_status(result)}))
        return 0
    if args.stage == "mappo":
        result = run_mappo(config)
        print(json.dumps({"updates": len(result["updates"]), **_stop_status(result)}))
        return 0
    if args.stage == "self_play":
        result = run_self_play(config)
        print(json.dumps({"updates": len(result["updates"]), **_stop_status(result)}))
        return 0
    if args.stage == "joint_finetuning":
        result = run_joint_finetuning(config)
        print(json.dumps({"updates": len(result["updates"])}))
        return 0
    raise ContractError(f"unsupported stage: {args.stage}")


if __name__ == "__main__":
    raise SystemExit(main())
