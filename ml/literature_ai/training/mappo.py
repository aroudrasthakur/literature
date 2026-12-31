from __future__ import annotations

import numpy as np
import torch
from torch import nn

from literature_ai.contracts.catalog import CARD_COUNT, card_index
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.observation import parse_observation
from literature_ai.contracts.seats import PLAYER_COUNT, seat_index
from literature_ai.data.training_view import merged_actor_history, parse_actor_input
from literature_ai.models.embeddings import (
    batch_event_tensors,
    encode_actor_input_vector,
    events_to,
)
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.reasoning.constraints import IMPOSSIBLE, POSSIBLE
from literature_ai.training.config import TrainingConfig
from literature_ai.training.ownership import check_ownership_labels, ownership_loss
from literature_ai.training.policy_batch import RolloutBatch
from literature_ai.training.profiling import StepObserver
from literature_ai.training.rollout_buffer import DecisionRecord
from literature_ai.training.rollouts import critic_from_bridge, restore_events, score_record

MINIBATCH_METRICS = {
    "loss": "total_loss",
    "policy_loss": "actor_loss",
    "value_loss": "critic_loss",
}


def ppo_policy_loss(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    clip: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    ratio = torch.exp(new_log_probs - old_log_probs)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * advantages
    loss = -torch.min(unclipped, clipped).mean()
    approx_kl = float((old_log_probs - new_log_probs).mean().detach())
    clip_fraction = float(((ratio - 1.0).abs() > clip).float().mean().detach())
    return loss, {
        "approx_kl": approx_kl,
        "clip_fraction": clip_fraction,
        "ratio_mean": float(ratio.mean().detach()),
    }


def rollout_batch(
    policy: TrainablePolicy, records: list[DecisionRecord], device: torch.device
) -> RolloutBatch | None:
    """The records as one batch, or None when one of them was not encoded in a rollout."""
    views = [record.view for record in records if record.view is not None]
    if len(views) != len(records):
        return None
    return RolloutBatch(
        policy,
        views,
        [record.selected_index for record in records],
        [critic_from_bridge(record.critic_input, record.difficulty / 100.0) for record in records],
        device,
        rollout_encodings=[getattr(record, "rollout_encoding", None) for record in records],
    )


def recompute_record_outputs(
    policy: TrainablePolicy,
    records: list[DecisionRecord],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    log_probs = []
    entropies = []
    values = []
    # One record at a time. Training uses `RolloutBatch.evaluate`, which must agree with this.
    for record in records:
        logits, mask = score_record(policy, record, device)
        selected_log_prob = policy.action_log_probs(logits, mask)[0, record.selected_index]
        log_probs.append(selected_log_prob)
        entropies.append(policy.entropy(logits, mask)[0])
        values.append(
            policy.value(
                critic_from_bridge(record.critic_input, record.difficulty / 100.0),
                device,
            )[0, 0]
        )
    return torch.stack(log_probs), torch.stack(entropies), torch.stack(values)


def auxiliary_ownership_loss(
    policy: TrainablePolicy,
    records: list[DecisionRecord],
    device: torch.device,
) -> torch.Tensor:
    """Ownership loss on rollout records. The true owners are targets, never inputs."""
    losses = []
    for record in records:
        logits, owners, own_hand = _ownership_prediction(policy, record, device)
        unresolved = owners >= 0
        unknown = unresolved & ~own_hand
        if not unknown.any():
            continue
        # The labels are checked here, where they are still in main memory.
        constraints = np.asarray(record.constraints)
        cards = np.flatnonzero(unresolved)
        check_ownership_labels(
            unknown.sum(), (constraints[cards, owners[cards]] == IMPOSSIBLE).sum()
        )
        # Keep the ActorInput training objective identical to supervised learning.
        # The observation-derived constraints above still validate the labels.
        if "playerId" not in record.observation:
            constraints = np.full_like(constraints, POSSIBLE)
        loss, _checks = ownership_loss(
            logits,
            torch.tensor(owners, dtype=torch.long, device=device).unsqueeze(0),
            torch.tensor(unresolved, device=device).unsqueeze(0),
            torch.tensor(unknown, device=device).unsqueeze(0),
            torch.tensor(constraints, dtype=torch.int8, device=device).unsqueeze(0),
        )
        losses.append(loss)
    if not losses:
        return torch.zeros((), device=device)
    return torch.stack(losses).mean()


def _ownership_prediction(
    policy: TrainablePolicy, record: DecisionRecord, device: torch.device
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Ownership logits, with the true owners and own hand in the same seat order."""
    owners = np.asarray(record.critic_input["trueOwners"], dtype=np.int64)
    if "playerId" in record.observation:
        observation = parse_observation(record.observation, now_ms=record.now_ms)
        encoded = policy.ownership_logits(
            [observation], [restore_events(record)], [record.difficulty / 100.0], device
        )
        owners[np.asarray(observation.resolved_mask(), dtype=bool)] = -1
        return encoded["ownership_logits"], owners, np.asarray(observation.own_hand_mask(), bool)
    actor_input = parse_actor_input(record.observation)
    history = merged_actor_history(actor_input)
    vector = encode_actor_input_vector(actor_input, record.difficulty / 100.0)
    events = batch_event_tensors([history], [len(history)])
    encoded = policy.transformer(
        torch.tensor(vector, dtype=torch.float32, device=device).unsqueeze(0),
        events_to(events, device),
    )
    # The critic numbers seats absolutely; the actor counts from its own seat.
    relative = (owners - seat_index(record.seat_id)) % PLAYER_COUNT
    own_hand = np.zeros(CARD_COUNT, dtype=bool)
    own_hand[[card_index(card_id) for card_id in actor_input["ownHand"]]] = True
    return encoded["ownership_logits"], np.where(owners < 0, -1, relative), own_hand


def mappo_update(
    policy: TrainablePolicy,
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    values: torch.Tensor,
    returns: torch.Tensor,
    entropy: torch.Tensor,
    config: TrainingConfig,
    actor_optimizer: torch.optim.Optimizer,
    critic_optimizer: torch.optim.Optimizer,
    auxiliary_loss: torch.Tensor | None = None,
    observer: StepObserver | None = None,
) -> dict[str, float]:
    observer = observer or StepObserver(None, new_log_probs.device)
    policy_loss, stats = ppo_policy_loss(new_log_probs, old_log_probs, advantages, config.ppo_clip)
    value_loss = torch.mean((values - returns) ** 2)
    entropy_bonus = entropy.mean()
    loss = policy_loss + config.value_coef * value_loss - config.entropy_coef * entropy_bonus
    if auxiliary_loss is not None and config.aux_belief_coef > 0:
        loss = loss + config.aux_belief_coef * auxiliary_loss
    if not torch.isfinite(loss):
        raise ContractError("nonfinite MAPPO loss")
    actor_optimizer.zero_grad()
    critic_optimizer.zero_grad()
    with observer.phase("backward", on_device=True):
        loss.backward()
    actor_params = list(policy.actor.parameters())
    if not config.freeze_belief_encoder:
        actor_params.extend(policy.transformer.parameters())
    trainable = actor_params + list(policy.critic.parameters())
    for parameter in trainable:
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            actor_optimizer.zero_grad()
            critic_optimizer.zero_grad()
            raise ContractError("nonfinite MAPPO gradient")
    actor_norm = nn.utils.clip_grad_norm_(actor_params, config.grad_clip)
    critic_norm = nn.utils.clip_grad_norm_(policy.critic.parameters(), config.grad_clip)
    if not torch.isfinite(actor_norm) or not torch.isfinite(critic_norm):
        actor_optimizer.zero_grad()
        critic_optimizer.zero_grad()
        raise ContractError("nonfinite MAPPO gradient norm")
    with observer.phase("optimizer", on_device=True):
        actor_optimizer.step()
        critic_optimizer.step()
    return {
        "loss": float(loss.detach()),
        "policy_loss": float(policy_loss.detach()),
        "value_loss": float(value_loss.detach()),
        "entropy": float(entropy_bonus.detach()),
        "actor_grad_norm": float(actor_norm),
        "critic_grad_norm": float(critic_norm),
        **stats,
    }


def mappo_optimize(
    policy: TrainablePolicy,
    records: list[DecisionRecord],
    advantages: torch.Tensor,
    returns: torch.Tensor,
    config: TrainingConfig,
    actor_optimizer: torch.optim.Optimizer,
    critic_optimizer: torch.optim.Optimizer,
    device: torch.device,
    observer: StepObserver | None = None,
    update: int = 0,
    batch: RolloutBatch | None = None,
) -> dict[str, float]:
    observer = observer or StepObserver(None, device)
    if not records:
        raise ContractError("MAPPO update requires current-policy records")
    policy.set_train_mode(config.freeze_belief_encoder)
    batch = batch or rollout_batch(policy, records, device)
    last_stats: dict[str, float] = {}
    old_log_probs = torch.tensor(
        [record.old_log_prob for record in records],
        dtype=torch.float32,
        device=device,
    )
    # Each update has its own order, and a resumed run draws the same one.
    rng = torch.Generator(device="cpu").manual_seed(config.seed + update)
    for _epoch in range(config.ppo_epochs):
        order = torch.randperm(len(records), generator=rng).tolist()
        for start in range(0, len(order), config.batch_size):
            batch_indices = order[start : start + config.batch_size]
            batch_records = [records[index] for index in batch_indices]
            batch_advantages = advantages[batch_indices]
            batch_returns = returns[batch_indices]
            batch_old = old_log_probs[batch_indices]
            with observer.phase("forward"):
                new_log_probs, entropy, values = (
                    recompute_record_outputs(policy, batch_records, device)
                    if batch is None
                    else batch.evaluate(batch_indices)
                )
            auxiliary = None
            if config.aux_belief_coef > 0:
                auxiliary = auxiliary_ownership_loss(policy, batch_records, device)
            last_stats = mappo_update(
                policy,
                new_log_probs,
                batch_old,
                batch_advantages,
                values,
                batch_returns,
                entropy,
                config,
                actor_optimizer,
                critic_optimizer,
                auxiliary,
                observer=observer,
            )
            explained = _explained_variance(values.detach(), batch_returns.detach())
            last_stats["explained_variance"] = explained
            observer.end_step(
                {f"mappo/{MINIBATCH_METRICS.get(key, key)}": v for key, v in last_stats.items()},
                samples=len(batch_records),
            )
    return last_stats


def _explained_variance(values: torch.Tensor, returns: torch.Tensor) -> float:
    if returns.numel() < 2:
        return 0.0
    variance = torch.var(returns, unbiased=False)
    if float(variance) < 1e-8:
        return 0.0
    return float(1.0 - torch.var(returns - values, unbiased=False) / variance)
