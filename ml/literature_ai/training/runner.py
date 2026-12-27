from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from literature_ai.contracts.actions import ActionCandidate, enumerate_legal_candidates
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.observation import parse_observation
from literature_ai.data.dataset import (
    InMemorySupervisedDataset,
    load_imitation_jsonl,
    load_supervised_jsonl,
)
from literature_ai.environments.pettingzoo_env import LiteratureAECEnv
from literature_ai.inference.agent import LiteratureAgent
from literature_ai.models.config import ModelConfig
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training.advantages import compute_rollout_advantages, normalize_advantages
from literature_ai.training.checkpoints import (
    load_training_checkpoint,
    restore_training_checkpoint,
    save_training_checkpoint,
)
from literature_ai.training.config import (
    TrainingConfig,
    build_optimizer,
    configure_runtime,
    resolve_device,
)
from literature_ai.training.imitation import Demonstration, train_behavior_cloning
from literature_ai.training.mappo import mappo_optimize, recompute_record_outputs
from literature_ai.training.metrics import ExperimentLogger
from literature_ai.training.rewards import RewardConfig, RewardTracker
from literature_ai.training.rollout_buffer import LOG_PROB_TOLERANCE
from literature_ai.training.rollouts import collect_policy_rollout
from literature_ai.training.self_play import build_seat_agents
from literature_ai.training.supervised import train_supervised


def _require_dataset(config: TrainingConfig) -> InMemorySupervisedDataset:
    if not config.dataset_path:
        raise ContractError("supervised training requires datasetPath; no dataset was generated")
    return load_supervised_jsonl(config.dataset_path)


def run_supervised(config: TrainingConfig) -> dict:
    configure_runtime(config)
    dataset = _require_dataset(config)
    device = resolve_device(config)
    agents = build_seat_agents(config.seed, 100, ModelConfig())
    policy = TrainablePolicy(agents["A1"].transformer, agents["A1"].actor, agents["A1"].critic)
    result = train_supervised(policy, dataset, dataset, config, device)
    logger = ExperimentLogger(config.log_dir, config.to_dict())
    for row in result["history"]:
        logger.log(row)
    logger.close({"best_validation_nll": result["best_validation_nll"]})
    save_training_checkpoint(
        Path(config.checkpoint_dir) / "supervised.pt",
        policy,
        config,
        policy.config,
        step=len(result["history"]),
        policy_version="supervised-smoke",
        supervised_optimizer=result["optimizer"],
    )
    return result


def run_imitation(config: TrainingConfig) -> dict:
    if not config.demonstration_path:
        raise ContractError(
            "imitation requires demonstrationPath; no demonstrations were generated"
        )
    configure_runtime(config)
    dataset = load_imitation_jsonl(config.demonstration_path)
    device = resolve_device(config)
    agents = build_seat_agents(config.seed, 100, ModelConfig())
    policy = TrainablePolicy(agents["A1"].transformer, agents["A1"].actor, agents["A1"].critic)
    policy.set_train_mode(freeze_belief_encoder=True)
    demonstrations = []
    agent = LiteratureAgent.create("A1", 100, config.seed)
    for example in dataset.examples:
        observation = parse_observation(example.observation)
        reconstruction = agent.observe(observation)
        candidates = [
            ActionCandidate(kind=str(payload["type"]), payload=payload)
            for payload in example.candidates
        ]
        legal = enumerate_legal_candidates(observation)
        if [candidate.payload for candidate in legal] != example.candidates:
            raise ContractError("demonstration candidate ordering does not match legal actions")
        logits, mask = policy.score_candidates(
            observation,
            reconstruction.observation_repr.to(device),
            reconstruction.card_repr.to(device),
            torch.tensor(reconstruction.beliefs.ownership, dtype=torch.float32, device=device),
            torch.tensor(reconstruction.beliefs.set_beliefs, dtype=torch.float32, device=device),
            torch.tensor(reconstruction.features.values, dtype=torch.float32, device=device),
            example.difficulty / 100.0,
            candidates,
            device,
        )
        demonstrations.append(
            Demonstration(
                logits=logits[0],
                mask=mask[0],
                selected_index=example.selected_index,
                candidate_order=tuple(str(item.get("type")) for item in example.candidates),
                observation=example.observation,
                retained_event_ids=tuple(event.event_id for event in example.history),
                difficulty=example.difficulty,
            )
        )
    return train_behavior_cloning(policy, demonstrations, config)


def run_mappo(config: TrainingConfig, resume_path: str | None = None) -> dict:
    configure_runtime(config)
    device = resolve_device(config)
    agents = build_seat_agents(config.seed, 100, ModelConfig())
    policy = TrainablePolicy(agents["A1"].transformer, agents["A1"].actor, agents["A1"].critic)
    policy.set_train_mode(config.freeze_belief_encoder)
    env = LiteratureAECEnv(max_transitions=config.max_transitions_per_game)
    tracker = RewardTracker(RewardConfig.load(config.reward_config))
    logger = ExperimentLogger(config.log_dir, config.to_dict())
    actor_params = list(policy.actor.parameters())
    if not config.freeze_belief_encoder:
        actor_params.extend(policy.transformer.parameters())
    actor_optimizer = build_optimizer(actor_params, config)
    critic_optimizer = build_optimizer(policy.critic.parameters(), config)
    start_step = 0
    if resume_path:
        payload = restore_training_checkpoint(
            resume_path, policy, actor_optimizer, critic_optimizer
        )
        start_step = int(payload["step"])
    started = time.time()
    updates = []
    completed = 0
    truncated = 0
    try:
        for update in range(start_step, start_step + config.max_updates):
            if time.time() - started > config.wall_clock_seconds:
                break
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
            )
            if buffer.terminated:
                completed += 1
            if buffer.truncated:
                truncated += 1
            records, advantages, returns = compute_rollout_advantages(
                buffer, config.gamma, config.gae_lambda
            )
            current = [
                (record, advantage, ret)
                for record, advantage, ret in zip(records, advantages, returns, strict=True)
                if record.current_policy
            ]
            if not current:
                raise ContractError("MAPPO smoke collected no current-policy decisions")
            current_records = [item[0] for item in current]
            policy.set_eval_mode()
            with torch.no_grad():
                recomputed, _entropy, _values = recompute_record_outputs(
                    policy, current_records, device
                )
            stored = torch.tensor(
                [record.old_log_prob for record in current_records], dtype=torch.float32
            )
            if torch.max(torch.abs(recomputed.cpu() - stored)) > LOG_PROB_TOLERANCE:
                raise ContractError(
                    "recomputed masked action log probabilities diverged from the behavior policy"
                )
            stats = mappo_optimize(
                policy,
                current_records,
                torch.tensor(
                    normalize_advantages(
                        np.asarray([item[1] for item in current], dtype=np.float64)
                    ),
                    dtype=torch.float32,
                    device=device,
                ),
                torch.tensor([item[2] for item in current], dtype=torch.float32, device=device),
                config,
                actor_optimizer,
                critic_optimizer,
                device,
            )
            updates.append(stats)
            logger.log(
                {
                    "update": update,
                    **stats,
                    "decisions": len(current_records),
                    "completed_matches": completed,
                    "truncated_matches": truncated,
                    "throughput_decisions_per_second": len(current_records)
                    / max(time.time() - started, 1e-6),
                }
            )
        save_training_checkpoint(
            Path(config.checkpoint_dir) / "mappo.pt",
            policy,
            config,
            policy.config,
            step=start_step + len(updates),
            policy_version="mappo-smoke",
            actor_optimizer=actor_optimizer,
            critic_optimizer=critic_optimizer,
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
        )
        raise
    finally:
        env.close()
    return {"updates": updates, "completed": completed, "truncated": truncated}


def resume(checkpoint: str) -> dict:
    payload = load_training_checkpoint(checkpoint)
    config = TrainingConfig.from_dict(payload["trainingConfig"])
    if config.stage in {"mappo", "self_play"}:
        result = run_mappo(config, resume_path=checkpoint)
        return {
            "step": payload["step"],
            "policyVersion": payload["policyVersion"],
            "resumeBoundary": payload["resumeBoundary"],
            "updates": len(result["updates"]),
        }
    return {
        "step": payload["step"],
        "policyVersion": payload["policyVersion"],
        "resumeBoundary": payload["resumeBoundary"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Literature AI training runner")
    parser.add_argument("--stage", choices=["supervised", "imitation", "mappo", "self_play"])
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
    if args.stage in {"mappo", "self_play"}:
        result = run_mappo(config)
        print(json.dumps({"updates": len(result["updates"])}))
        return 0
    raise ContractError(f"unsupported stage: {args.stage}")


if __name__ == "__main__":
    raise SystemExit(main())
