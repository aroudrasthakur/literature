from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.seats import team_of
from literature_ai.data.records import StreamedRecords
from literature_ai.environments.pettingzoo_env import LiteratureAECEnv
from literature_ai.models.config import ModelConfig
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training.advantages import compute_rollout_advantages, normalize_advantages
from literature_ai.training.checkpoints import (
    check_outputs,
    check_resume,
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
from literature_ai.training.imitation import evaluate_behavior_cloning, train_behavior_cloning
from literature_ai.training.mappo import mappo_optimize, recompute_record_outputs
from literature_ai.training.metrics import ExperimentLogger
from literature_ai.training.observability import (
    WANDB_MODES,
    environment_metadata,
    training_metadata,
)
from literature_ai.training.population import (
    OpponentPopulation,
    OpponentSpec,
    default_self_play_population,
)
from literature_ai.training.profiling import StepObserver
from literature_ai.training.rewards import RewardConfig, RewardTracker
from literature_ai.training.rollout_buffer import LOG_PROB_TOLERANCE, RolloutBuffer
from literature_ai.training.rollouts import collect_policy_rollout
from literature_ai.training.self_play import (
    _apply_difficulty,
    assign_match_controllers,
    build_match_runtime,
    build_seat_agents,
)
from literature_ai.training.supervised import train_supervised


def _model_config(config: TrainingConfig) -> ModelConfig:
    if config.model_config_path:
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
        }
        if payload.get("supervisedOptimizer") is not None:
            resume_state["supervisedOptimizer"] = payload["supervisedOptimizer"]
    with data_plan.open() as data:
        _reject_reused_games(payload, data.validation)
        policy.to(device)
        with _open_logger(config, policy, payload, device, data.metadata) as logger:
            saver = _SupervisedSaver(config, policy, data, logger, resume_state)
            _restore_generators(payload, resume_state)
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
            saver.save_best(result)
            logger.close({"best_validation_nll": result["best_validation_nll"]})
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
    check_outputs(config, ("imitation.pt", "imitation-latest.pt"))
    device = resolve_device(config)
    policy, _agents, payload = _load_stage_policy(config)
    extras = _resumed_extras(config, payload, data_plan)
    resume_state = None
    if payload is not None and extras is not None:
        resume_state = {
            "epoch": extras.get("epoch", payload.get("epoch", 0)),
            "minibatch": extras.get("minibatch", 0),
            "epoch_totals": extras.get("epochTotals"),
            "losses": extras.get("losses", []),
            "last_epoch_loss": extras.get("lastEpochLoss", float("nan")),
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
    def save(state: dict[str, Any], name: str = "imitation-latest", **metrics: Any) -> None:
        started = time.perf_counter()
        path = Path(config.checkpoint_dir) / f"{name}.pt"
        save_training_checkpoint(
            path,
            policy,
            config,
            policy.config,
            step=len(state["losses"]),
            policy_version=name,
            imitation_optimizer=state["optimizer"],
            extras={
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
            },
            rng_state=capture_rng_state(),
            resume_boundary="completed_minibatch",
            replace_own=True,
        )
        logger.checkpoint(
            path,
            "latest",
            step=state["global_step"],
            epoch=state["epoch"],
            validation_loss=metrics.get("nll"),
            save_seconds=time.perf_counter() - started,
        )

    result = train_behavior_cloning(
        policy, data.train, config, device, resume_state=resume_state, logger=logger, save=save
    )
    metrics: dict[str, Any] = {}
    if data.validation is not None:
        started = time.perf_counter()
        metrics = evaluate_behavior_cloning(policy, data.validation, device)
        logger.emit(
            "validation",
            {
                "validation/loss": metrics["nll"],
                "validation/loss_gap": metrics["nll"] - result["last_epoch_loss"],
                "validation/records": metrics["count"],
                "validation/games": len(data.validation.game_ids()),
                "imitation/action_accuracy": metrics["accuracy"],
                "imitation/policy_entropy": metrics["policy_entropy"],
                "performance/validation_seconds": time.perf_counter() - started,
                **{
                    f"imitation/by_action/{kind}/{name}": value
                    for kind, row in metrics["by_action_type"].items()
                    for name, value in row.items()
                },
            },
            step=result["global_step"],
            epoch=result["epoch"],
        )
    save(result, "imitation", **metrics)
    result.update(metrics)
    logger.close({"mean_loss": result["mean_loss"], **metrics})
    return result


def _verify_behavior_probabilities(policy: TrainablePolicy, records, device: torch.device) -> None:
    policy.set_eval_mode()
    with torch.no_grad():
        recomputed, _entropy, _values = recompute_record_outputs(policy, records, device)
    stored = torch.tensor([record.old_log_prob for record in records], dtype=torch.float32)
    if torch.max(torch.abs(recomputed.cpu() - stored)) > LOG_PROB_TOLERANCE:
        raise ContractError(
            "recomputed masked action log probabilities diverged from the behavior policy"
        )
    ratios = torch.exp(recomputed.cpu() - stored)
    if torch.max(torch.abs(ratios - 1.0)) > 1e-4:
        raise ContractError("initial PPO probability ratios diverged from 1")
    for record in records:
        if record.behavior_log_prob is None:
            raise ContractError("rollout is missing the original behavior log probability")
        if abs(record.behavior_log_prob - record.old_log_prob) > LOG_PROB_TOLERANCE:
            raise ContractError("stored behavior log probability was overwritten")
        if record.selected_index < 0 or record.selected_index >= len(record.candidates):
            raise ContractError("stored candidate ordering is invalid")
        if not bool(record.action_mask[record.selected_index]):
            raise ContractError("stored action mask marked the selected action illegal")


def _optimize_buffer(
    policy: TrainablePolicy,
    buffer,
    config: TrainingConfig,
    actor_optimizer,
    critic_optimizer,
    device: torch.device,
    observer: StepObserver | None = None,
) -> dict[str, float]:
    records, advantages, returns = compute_rollout_advantages(
        buffer, config.gamma, config.gae_lambda
    )
    current = [
        (record, advantage, ret)
        for record, advantage, ret in zip(records, advantages, returns, strict=True)
        if record.current_policy
    ]
    if not current:
        raise ContractError("MAPPO collected no current-policy decisions")
    current_records = [item[0] for item in current]
    _verify_behavior_probabilities(policy, current_records, device)
    if not np.isfinite(advantages).all() or not np.isfinite(returns).all():
        raise ContractError("nonfinite advantages or returns")
    return mappo_optimize(
        policy,
        current_records,
        torch.tensor(
            normalize_advantages(np.asarray([item[1] for item in current], dtype=np.float64)),
            dtype=torch.float32,
            device=device,
        ),
        torch.tensor([item[2] for item in current], dtype=torch.float32, device=device),
        config,
        actor_optimizer,
        critic_optimizer,
        device,
        observer,
    )


def _update_metrics(
    config: TrainingConfig,
    buffer: RolloutBuffer,
    observer: StepObserver,
    update: int,
    completed: int,
    truncated: int,
    timings: tuple[float, float, float],
) -> dict[str, float]:
    """One update: optimizer figures averaged over its minibatches, and its game."""
    started, rolled_out, optimized = timings
    difficulties = list(buffer.match_difficulties.values())
    metrics = {
        **observer.collect(),
        "mappo/update": update,
        "mappo/team_reward_a": sum(row["A1"] for row in buffer.transition_rewards),
        "mappo/team_reward_b": sum(row["B1"] for row in buffer.transition_rewards),
        "mappo/decisions": len(buffer.current_policy_records()),
        "mappo/completed_games": completed,
        "mappo/truncated_games": truncated,
        "mappo/timeouts": buffer.timeout_count,
        "mappo/illegal_actions": buffer.illegal_action_count,
        "mappo/actor_learning_rate": config.actor_lr(),
        "mappo/critic_learning_rate": config.critic_lr(),
        "performance/rollout_seconds": rolled_out - started,
        "performance/update_seconds": optimized - rolled_out,
        "performance/decisions_per_second": len(buffer.records) / max(rolled_out - started, 1e-9),
    }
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
        self.opponents = {"current": 0, "random": 0, "checkpoint": 0}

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
    policy.to(device)
    env = LiteratureAECEnv(max_transitions=config.max_transitions_per_game)
    tracker = RewardTracker(RewardConfig.load(config.reward_config))
    actor_params = list(policy.actor.parameters())
    if not config.freeze_belief_encoder:
        actor_params.extend(policy.transformer.parameters())
    actor_optimizer = build_optimizer(actor_params, config, learning_rate=config.actor_lr())
    critic_optimizer = build_optimizer(
        policy.critic.parameters(), config, learning_rate=config.critic_lr()
    )
    start_step = 0
    difficulty_sampler = DifficultySampler(random.Random(config.seed + 50_000))
    if payload is not None and config.initialization_mode == "resume":
        restore_training_checkpoint(
            config.resume_checkpoint or "",
            policy,
            actor_optimizer,
            critic_optimizer,
            expected_stage=config.stage,
        )
        start_step = int(payload["step"])
        extras = payload.get("extras") or {}
        if extras.get("difficultySampler"):
            difficulty_sampler.restore(extras["difficultySampler"])
    started = time.time()
    deadline = started + config.wall_clock_seconds
    frequency = config.checkpoint_frequency
    planned = range(start_step + 1, start_step + config.max_updates + 1)
    check_outputs(config, ["mappo.pt", *(f"mappo-{n}.pt" for n in planned if n % frequency == 0)])
    updates = []
    completed = 0
    truncated = 0
    games = 0
    logger = _open_logger(config, policy, payload, device)
    observer = StepObserver(
        logger,
        device,
        start_step=int(_saved_observability(payload).get("globalStep") or 0)
        if config.initialization_mode == "resume"
        else 0,
        automatic=False,
    )
    try:
        for update in range(start_step, start_step + config.max_updates):
            if time.time() > deadline or games >= config.max_games:
                break
            difficulties = assign_match_difficulties(config, {}, difficulty_sampler)
            for seat, agent in agents.items():
                _apply_difficulty(agent, difficulties[seat])
            update_started = time.perf_counter()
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
            games += 1
            if buffer.terminated:
                completed += 1
            if buffer.truncated:
                truncated += 1
            rolled_out = time.perf_counter()
            observer.restart_clock()
            stats = _optimize_buffer(
                policy, buffer, config, actor_optimizer, critic_optimizer, device, observer
            )
            updates.append(stats)
            timings = (update_started, rolled_out, time.perf_counter())
            logger.emit(
                "update",
                _update_metrics(config, buffer, observer, update, completed, truncated, timings),
                step=observer.step,
                record={
                    "update": update,
                    **stats,
                    "decisions": len(buffer.current_policy_records()),
                    "completed_matches": completed,
                    "truncated_matches": truncated,
                    "boundary_reason": buffer.boundary_reason,
                    "throughput_decisions_per_second": len(buffer.records)
                    / max(time.time() - started, 1e-6),
                },
            )
            if (update + 1) % config.checkpoint_frequency == 0:
                save_started = time.perf_counter()
                periodic_path = Path(config.checkpoint_dir) / f"mappo-{update + 1}.pt"
                save_training_checkpoint(
                    periodic_path,
                    policy,
                    config,
                    policy.config,
                    step=update + 1,
                    policy_version=f"mappo-{update + 1}",
                    actor_optimizer=actor_optimizer,
                    critic_optimizer=critic_optimizer,
                    rng_state=capture_rng_state(),
                    extras={
                        "difficultySampler": difficulty_sampler.state(),
                        "observability": logger.checkpoint_state(observer.step),
                    },
                )
                logger.checkpoint(
                    periodic_path,
                    "periodic",
                    step=observer.step,
                    save_seconds=time.perf_counter() - save_started,
                )
                prune_checkpoints(config.checkpoint_dir, config.max_retained_checkpoints)
        save_started = time.perf_counter()
        final_path = Path(config.checkpoint_dir) / "mappo.pt"
        save_training_checkpoint(
            final_path,
            policy,
            config,
            policy.config,
            step=start_step + len(updates),
            policy_version="mappo",
            actor_optimizer=actor_optimizer,
            critic_optimizer=critic_optimizer,
            rng_state=capture_rng_state(),
            extras={
                "difficultySampler": difficulty_sampler.state(),
                "observability": logger.checkpoint_state(observer.step),
            },
        )
        logger.checkpoint(
            final_path,
            "latest",
            step=observer.step,
            save_seconds=time.perf_counter() - save_started,
        )
        logger.close({"updates": len(updates), "completed": completed, "truncated": truncated})
    except KeyboardInterrupt:
        interrupted_path = Path(config.checkpoint_dir) / "interrupted.pt"
        save_training_checkpoint(
            interrupted_path,
            policy,
            config,
            policy.config,
            step=start_step + len(updates),
            policy_version="mappo-interrupted",
            actor_optimizer=actor_optimizer,
            critic_optimizer=critic_optimizer,
            rng_state=capture_rng_state(),
            extras={
                "difficultySampler": difficulty_sampler.state(),
                "observability": logger.checkpoint_state(observer.step),
            },
        )
        logger.checkpoint(interrupted_path, "interrupted", step=observer.step)
        raise
    finally:
        logger.__exit__(*sys.exc_info())
        env.close()
    return {"updates": updates, "completed": completed, "truncated": truncated}


def run_self_play(config: TrainingConfig) -> dict:
    configure_runtime(config)
    check_outputs(config, ("self_play.pt",))
    device = resolve_device(config)
    policy, agents, payload = _load_stage_policy(config)
    policy.to(device)
    env = LiteratureAECEnv(max_transitions=config.max_transitions_per_game)
    tracker = RewardTracker(RewardConfig.load(config.reward_config))
    curriculum = CurriculumScheduler(CurriculumConfig.load(config.curriculum_config))
    population = (
        OpponentPopulation.load(config.opponent_population)
        if config.opponent_population
        else default_self_play_population()
    )
    extras = (payload or {}).get("extras") or {}
    if payload and payload.get("population"):
        stored = payload["population"]
        if isinstance(stored, dict):
            population = OpponentPopulation.from_state(stored)
        else:
            population = OpponentPopulation.from_state({"members": stored})
    elif extras.get("populationState"):
        population = OpponentPopulation.from_state(extras["populationState"])
    if payload and payload.get("curriculumState"):
        curriculum.restore(payload["curriculumState"])
    actor_params = list(policy.actor.parameters())
    if not config.freeze_belief_encoder:
        actor_params.extend(policy.transformer.parameters())
    actor_optimizer = build_optimizer(actor_params, config, learning_rate=config.actor_lr())
    critic_optimizer = build_optimizer(
        policy.critic.parameters(), config, learning_rate=config.critic_lr()
    )
    start_step = 0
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
        start_step = int(payload["step"])
        if extras.get("difficultySampler"):
            difficulty_sampler.restore(extras["difficultySampler"])
        if extras.get("opponentRng"):
            opponent_rng.setstate(extras["opponentRng"])
    started = time.time()
    deadline = started + config.wall_clock_seconds
    updates = []
    frozen_cache = PolicyCache(config.policy_cache_capacity)
    streams = seat_rng_streams(config.seed)
    if payload is not None and config.initialization_mode == "resume" and payload.get("rng"):
        seat_state = payload["rng"].get("seats")
        if isinstance(seat_state, dict):
            for seat, state in seat_state.items():
                if seat in streams:
                    streams[seat].restore(state)
    seat_rngs = {seat: stream.python for seat, stream in streams.items()}
    games = 0
    tally = _SelfPlayTally()
    logger = _open_logger(config, policy, payload, device)
    observer = StepObserver(
        logger,
        device,
        start_step=int(_saved_observability(payload).get("globalStep") or 0)
        if config.initialization_mode == "resume"
        else 0,
        automatic=False,
    )
    try:
        for update in range(start_step, start_step + config.max_updates):
            if time.time() > deadline or games >= config.max_games:
                break
            mode = curriculum.next_mode(random.Random(config.seed + update).random())
            buffer = None
            difficulties = {}
            controlled = set()
            assignment = {}
            update_started = time.perf_counter()
            for attempt in range(16):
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
                if candidate.current_policy_records():
                    buffer = candidate
                    break
            if buffer is None:
                raise ContractError("self-play collected no current-policy decisions")
            games += 1
            rolled_out = time.perf_counter()
            observer.restart_clock()
            stats = _optimize_buffer(
                policy, buffer, config, actor_optimizer, critic_optimizer, device, observer
            )
            updates.append(
                {
                    **stats,
                    "mode": mode,
                    "current_seats": sorted(controlled),
                    "difficulties": dict(difficulties),
                }
            )
            tally.add(buffer, assignment)
            timings = (update_started, rolled_out, time.perf_counter())
            logger.emit(
                "update",
                {
                    **_update_metrics(
                        config,
                        buffer,
                        observer,
                        update,
                        tally.completed,
                        tally.truncated,
                        timings,
                    ),
                    **tally.metrics(population),
                    "self_play/policy_version": update,
                    "self_play/current_seats": len(controlled),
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
        save_started = time.perf_counter()
        final_path = Path(config.checkpoint_dir) / "self_play.pt"
        save_training_checkpoint(
            final_path,
            policy,
            config,
            policy.config,
            step=start_step + len(updates),
            policy_version="self-play",
            actor_optimizer=actor_optimizer,
            critic_optimizer=critic_optimizer,
            extras={
                "population": population.state()["members"],
                "populationState": population.state(),
                "curriculumState": curriculum.state(),
                "snapshotCounter": snapshot_counter,
                "difficultySampler": difficulty_sampler.state(),
                "opponentRng": opponent_rng.getstate(),
                "observability": logger.checkpoint_state(observer.step),
            },
            rng_state=capture_rng_state(streams),
        )
        logger.checkpoint(
            final_path,
            "latest",
            step=observer.step,
            save_seconds=time.perf_counter() - save_started,
        )
        population.save(Path(config.checkpoint_dir) / "population.json")
        logger.close({"updates": len(updates)})
    finally:
        logger.__exit__(*sys.exc_info())
        env.close()
    return {"updates": updates, "population": population.state()}


def run_joint_finetuning(config: TrainingConfig) -> dict:
    if config.freeze_belief_encoder or not config.joint_encoder_training:
        raise ContractError(
            "joint fine-tuning requires jointEncoderTraining and an unfrozen encoder"
        )
    return run_mappo(config)


def resume(
    checkpoint: str,
    observability: dict[str, Any] | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict:
    payload = load_training_checkpoint(checkpoint)
    config = TrainingConfig.from_dict(
        {
            **payload["trainingConfig"],
            **(overrides or {}),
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
        }
    if config.stage == "self_play":
        result = run_self_play(config)
        return {
            "step": payload["step"],
            "policyVersion": payload["policyVersion"],
            "resumeBoundary": payload["resumeBoundary"],
            "updates": len(result["updates"]),
        }
    if config.stage == "supervised":
        result = run_supervised(config)
        return {
            "step": payload["step"],
            "policyVersion": payload["policyVersion"],
            "resumeBoundary": payload["resumeBoundary"],
            "best_validation_nll": result["best_validation_nll"],
            "epoch": result["epoch"],
        }
    if config.stage == "imitation":
        result = run_imitation(config)
        return {
            "step": payload["step"],
            "policyVersion": payload["policyVersion"],
            "resumeBoundary": payload["resumeBoundary"],
            "mean_loss": result["mean_loss"],
            "epoch": result["epoch"],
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
    parser.add_argument("--resume")
    parser.add_argument("--device", choices=["cpu", "cuda"], help="override the config")
    parser.add_argument("--wandb", choices=WANDB_MODES, help="override observability.wandbMode")
    parser.add_argument("--run-name", help="override observability.runName")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override one config field, as JSON or plain text; also works with --resume",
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
        print(json.dumps(resume(args.resume, tracking, settings)))
        return 0
    if not args.stage:
        raise ContractError("explicit --stage is required")
    config = TrainingConfig.load(args.config)
    config = TrainingConfig.from_dict(
        {
            **config.to_dict(),
            **settings,
            "stage": args.stage,
            "observability": {**config.observability.to_dict(), **tracking},
        }
    )
    if args.stage == "supervised":
        print(json.dumps({"best_validation_nll": run_supervised(config)["best_validation_nll"]}))
        return 0
    if args.stage == "imitation":
        result = run_imitation(config)
        print(json.dumps({"mean_loss": result["mean_loss"]}))
        return 0
    if args.stage == "mappo":
        result = run_mappo(config)
        print(json.dumps({"updates": len(result["updates"])}))
        return 0
    if args.stage == "self_play":
        result = run_self_play(config)
        print(json.dumps({"updates": len(result["updates"])}))
        return 0
    if args.stage == "joint_finetuning":
        result = run_joint_finetuning(config)
        print(json.dumps({"updates": len(result["updates"])}))
        return 0
    raise ContractError(f"unsupported stage: {args.stage}")


if __name__ == "__main__":
    raise SystemExit(main())
