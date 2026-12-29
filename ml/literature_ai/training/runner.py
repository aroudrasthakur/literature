from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from literature_ai.contracts.errors import ContractError
from literature_ai.data.dataset import (
    InMemorySupervisedDataset,
    load_imitation_jsonl,
    load_supervised_jsonl,
    split_supervised_by_game,
    validate_game_split,
    validate_imitation_split,
    validate_split_manifest,
)
from literature_ai.environments.pettingzoo_env import LiteratureAECEnv
from literature_ai.models.config import ModelConfig
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training.advantages import compute_rollout_advantages, normalize_advantages
from literature_ai.training.checkpoints import (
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
    seat_rng_streams,
)
from literature_ai.training.controllers import PolicyCache
from literature_ai.training.curriculum import CurriculumConfig, CurriculumScheduler
from literature_ai.training.difficulty import DifficultySampler, assign_match_difficulties
from literature_ai.training.imitation import evaluate_behavior_cloning, train_behavior_cloning
from literature_ai.training.mappo import mappo_optimize, recompute_record_outputs
from literature_ai.training.metrics import ExperimentLogger
from literature_ai.training.population import OpponentPopulation, default_self_play_population
from literature_ai.training.rewards import RewardConfig, RewardTracker
from literature_ai.training.rollout_buffer import LOG_PROB_TOLERANCE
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


def _dataset_checksum(path: str | None) -> str | None:
    if not path:
        return None
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        return None
    digest = hashlib.sha256()
    digest.update(file_path.read_bytes())
    return digest.hexdigest()


def _require_dataset(config: TrainingConfig) -> InMemorySupervisedDataset:
    if not config.dataset_path:
        raise ContractError("supervised training requires datasetPath; no dataset was generated")
    return load_supervised_jsonl(config.dataset_path)


def _supervised_splits(
    config: TrainingConfig,
    dataset: InMemorySupervisedDataset,
) -> tuple[InMemorySupervisedDataset, InMemorySupervisedDataset, dict[str, Any]]:
    if config.validation_dataset_path:
        if any(getattr(example, "split", None) is not None for example in dataset.examples):
            train_examples = [
                example
                for example in dataset.examples
                if getattr(example, "split", None) == "train"
            ]
            if not train_examples:
                raise ContractError("supervised training requires the train split")
            dataset = InMemorySupervisedDataset(train_examples)
        validation = load_supervised_jsonl(config.validation_dataset_path, split="validation")
        validate_game_split(dataset, validation)
        manifest = {
            "trainGameIds": sorted(dataset.game_ids()),
            "validationGameIds": sorted(validation.game_ids()),
        }
        if config.split_manifest_path:
            supplied = json.loads(Path(config.split_manifest_path).read_text(encoding="utf-8"))
            validate_split_manifest(supplied, dataset, validation)
            manifest = supplied
        return dataset, validation, manifest
    train, validation = split_supervised_by_game(dataset, config.validation_fraction, config.seed)
    manifest = {
        "trainGameIds": sorted(train.game_ids()),
        "validationGameIds": sorted(validation.game_ids()),
        "seed": config.seed,
        "validationFraction": config.validation_fraction,
    }
    if config.split_manifest_path:
        supplied = json.loads(Path(config.split_manifest_path).read_text(encoding="utf-8"))
        validate_split_manifest(supplied, train, validation)
    return train, validation, manifest


def run_supervised(config: TrainingConfig) -> dict:
    configure_runtime(config)
    dataset = _require_dataset(config)
    train_data, validation_data, manifest = _supervised_splits(config, dataset)
    device = resolve_device(config)
    policy, _agents, payload = _load_stage_policy(config)
    resume_state = None
    if payload is not None and config.initialization_mode == "resume":
        extras = payload.get("extras") or {}
        if extras.get("latestState"):
            policy.transformer.load_state_dict(extras["latestState"])
        resume_state = {
            "supervisedOptimizer": payload.get("supervisedOptimizer"),
            "epoch": payload.get("epoch", payload.get("step", 0)),
            "best_validation_nll": extras.get("bestValidationNll", float("inf")),
            "early_stopping_stale": extras.get("earlyStoppingStale", 0),
            "best_state": extras.get("bestState"),
            "history": extras.get("history", []),
        }
        if payload.get("supervisedOptimizer") is None:
            resume_state.pop("supervisedOptimizer")
    result = train_supervised(
        policy, train_data, validation_data, config, device, resume_state=resume_state
    )
    logger = ExperimentLogger(config.log_dir, config.to_dict())
    for row in result["history"]:
        logger.log(row)
    logger.close({"best_validation_nll": result["best_validation_nll"]})
    latest_path = Path(config.checkpoint_dir) / "supervised-latest.pt"
    policy.transformer.load_state_dict(result["latest_state"])
    save_training_checkpoint(
        latest_path,
        policy,
        TrainingConfig.from_dict({**config.to_dict(), "allowOverwrite": True}),
        policy.config,
        step=int(result["epoch"]),
        policy_version="supervised-latest",
        supervised_optimizer=result["optimizer"],
        extras={
            "splitManifest": manifest,
            "datasetManifest": config.dataset_path,
            "datasetChecksum": _dataset_checksum(config.dataset_path),
            "epoch": result["epoch"],
            "bestValidationNll": result["best_validation_nll"],
            "earlyStoppingStale": result["early_stopping_stale"],
            "bestState": result["best_state"],
            "latestState": result["latest_state"],
            "history": result["history"],
        },
        rng_state=capture_rng_state(),
        resume_boundary="completed_epoch",
    )
    policy.transformer.load_state_dict(result["best_state"])
    save_training_checkpoint(
        Path(config.checkpoint_dir) / "supervised.pt",
        policy,
        config,
        policy.config,
        step=int(result["epoch"]),
        policy_version="supervised",
        supervised_optimizer=result["optimizer"],
        extras={
            "splitManifest": manifest,
            "datasetManifest": config.dataset_path,
            "datasetChecksum": _dataset_checksum(config.dataset_path),
            "epoch": result["epoch"],
            "bestValidationNll": result["best_validation_nll"],
            "earlyStoppingStale": result["early_stopping_stale"],
            "bestState": result["best_state"],
            "latestState": result["latest_state"],
            "history": result["history"],
            "bestCheckpoint": str(Path(config.checkpoint_dir) / "supervised.pt"),
            "latestCheckpoint": str(latest_path),
        },
        rng_state=capture_rng_state(),
        resume_boundary="completed_epoch",
    )
    result["split_manifest"] = manifest
    return result


def run_imitation(config: TrainingConfig) -> dict:
    if not config.demonstration_path:
        raise ContractError(
            "imitation requires demonstrationPath; no demonstrations were generated"
        )
    configure_runtime(config)
    dataset = load_imitation_jsonl(config.demonstration_path, split="train")
    device = resolve_device(config)
    policy, _agents, payload = _load_stage_policy(config)
    resume_state = None
    if payload is not None and config.initialization_mode == "resume":
        extras = payload.get("extras") or {}
        resume_state = {
            "imitationOptimizer": payload.get("imitationOptimizer"),
            "epoch": extras.get("epoch", payload.get("epoch", 0)),
            "minibatch": extras.get("minibatch", 0),
            "losses": extras.get("losses", []),
            "shuffleRng": extras.get("shuffleRng"),
        }
        if resume_state["imitationOptimizer"] is None:
            resume_state.pop("imitationOptimizer")
        if resume_state["shuffleRng"] is None:
            resume_state.pop("shuffleRng")
    result = train_behavior_cloning(
        policy, dataset.examples, config, device, resume_state=resume_state
    )
    metrics = {"mean_loss": result["mean_loss"]}
    split_report = None
    if config.validation_demonstration_path:
        validation = load_imitation_jsonl(config.validation_demonstration_path, split="validation")
        split_report = validate_imitation_split(dataset, validation)
        metrics.update(evaluate_behavior_cloning(policy, validation.examples, device))
    save_training_checkpoint(
        Path(config.checkpoint_dir) / "imitation.pt",
        policy,
        config,
        policy.config,
        step=len(result["losses"]),
        policy_version="imitation",
        imitation_optimizer=result["optimizer"],
        extras={
            "datasetManifest": config.demonstration_path,
            "datasetChecksum": _dataset_checksum(config.demonstration_path),
            "metrics": metrics,
            "epoch": result["epoch"],
            "minibatch": result["minibatch"],
            "losses": result["losses"],
            "shuffleRng": result["shuffleRng"],
            "splitReport": split_report,
        },
        rng_state=capture_rng_state(),
        resume_boundary="completed_minibatch",
    )
    result.update(metrics)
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
    )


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
    logger = ExperimentLogger(config.log_dir, config.to_dict())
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
    updates = []
    completed = 0
    truncated = 0
    games = 0
    try:
        for update in range(start_step, start_step + config.max_updates):
            if time.time() > deadline or games >= config.max_games:
                break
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
            games += 1
            if buffer.terminated:
                completed += 1
            if buffer.truncated:
                truncated += 1
            stats = _optimize_buffer(
                policy, buffer, config, actor_optimizer, critic_optimizer, device
            )
            updates.append(stats)
            logger.log(
                {
                    "update": update,
                    **stats,
                    "decisions": len(buffer.current_policy_records()),
                    "completed_matches": completed,
                    "truncated_matches": truncated,
                    "boundary_reason": buffer.boundary_reason,
                    "throughput_decisions_per_second": len(buffer.records)
                    / max(time.time() - started, 1e-6),
                }
            )
            if (update + 1) % config.checkpoint_frequency == 0:
                save_training_checkpoint(
                    Path(config.checkpoint_dir) / f"mappo-{update + 1}.pt",
                    policy,
                    config,
                    policy.config,
                    step=update + 1,
                    policy_version=f"mappo-{update + 1}",
                    actor_optimizer=actor_optimizer,
                    critic_optimizer=critic_optimizer,
                    rng_state=capture_rng_state(),
                    extras={"difficultySampler": difficulty_sampler.state()},
                )
                prune_checkpoints(config.checkpoint_dir, config.max_retained_checkpoints)
        save_training_checkpoint(
            Path(config.checkpoint_dir) / "mappo.pt",
            policy,
            config,
            policy.config,
            step=start_step + len(updates),
            policy_version="mappo",
            actor_optimizer=actor_optimizer,
            critic_optimizer=critic_optimizer,
            rng_state=capture_rng_state(),
            extras={"difficultySampler": difficulty_sampler.state()},
        )
        logger.close({"updates": len(updates), "completed": completed, "truncated": truncated})
    except KeyboardInterrupt:
        save_training_checkpoint(
            Path(config.checkpoint_dir) / "interrupted.pt",
            policy,
            config,
            policy.config,
            step=start_step + len(updates),
            policy_version="mappo-interrupted",
            actor_optimizer=actor_optimizer,
            critic_optimizer=critic_optimizer,
            rng_state=capture_rng_state(),
            extras={"difficultySampler": difficulty_sampler.state()},
        )
        raise
    finally:
        env.close()
    return {"updates": updates, "completed": completed, "truncated": truncated}


def run_self_play(config: TrainingConfig) -> dict:
    configure_runtime(config)
    device = resolve_device(config)
    policy, agents, payload = _load_stage_policy(config)
    policy.to(device)
    env = LiteratureAECEnv(max_transitions=config.max_transitions_per_game)
    tracker = RewardTracker(RewardConfig.load(config.reward_config))
    logger = ExperimentLogger(config.log_dir, config.to_dict())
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
    try:
        for update in range(start_step, start_step + config.max_updates):
            if time.time() > deadline or games >= config.max_games:
                break
            mode = curriculum.next_mode(random.Random(config.seed + update).random())
            buffer = None
            difficulties = {}
            controlled = set()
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
            stats = _optimize_buffer(
                policy, buffer, config, actor_optimizer, critic_optimizer, device
            )
            updates.append(
                {
                    **stats,
                    "mode": mode,
                    "current_seats": sorted(controlled),
                    "difficulties": dict(difficulties),
                }
            )
            logger.log({"update": update, "mode": mode, **stats})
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
                population.register_snapshot(
                    f"snapshot-{snapshot_counter}",
                    str(snapshot_path),
                    f"snapshot-{snapshot_counter}",
                )
        save_training_checkpoint(
            Path(config.checkpoint_dir) / "self_play.pt",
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
            },
            rng_state=capture_rng_state(streams),
        )
        population.save(Path(config.checkpoint_dir) / "population.json")
        logger.close({"updates": len(updates)})
    finally:
        env.close()
    return {"updates": updates, "population": population.state()}


def run_joint_finetuning(config: TrainingConfig) -> dict:
    if config.freeze_belief_encoder or not config.joint_encoder_training:
        raise ContractError(
            "joint fine-tuning requires jointEncoderTraining and an unfrozen encoder"
        )
    return run_mappo(config)


def resume(checkpoint: str) -> dict:
    payload = load_training_checkpoint(checkpoint)
    config = TrainingConfig.from_dict(
        {
            **payload["trainingConfig"],
            "initializationMode": "resume",
            "resumeCheckpoint": checkpoint,
            "allowOverwrite": True,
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Literature AI training runner")
    parser.add_argument(
        "--stage",
        choices=["supervised", "imitation", "mappo", "self_play", "joint_finetuning"],
    )
    parser.add_argument("--config", default="configs/training/smoke.json")
    parser.add_argument("--resume")
    args = parser.parse_args(argv)
    if args.resume:
        print(json.dumps(resume(args.resume)))
        return 0
    if not args.stage:
        raise ContractError("explicit --stage is required")
    config = TrainingConfig.load(args.config)
    config = TrainingConfig.from_dict({**config.to_dict(), "stage": args.stage})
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
