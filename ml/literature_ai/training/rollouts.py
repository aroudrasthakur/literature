from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch

from literature_ai.contracts.actions import ActionCandidate, enumerate_legal_candidates
from literature_ai.contracts.critic import CriticInput
from literature_ai.contracts.events import event_from_mapping
from literature_ai.contracts.observation import parse_observation
from literature_ai.contracts.seats import SEAT_IDS, team_of
from literature_ai.environments.pettingzoo_env import LiteratureAECEnv
from literature_ai.inference.agent import LiteratureAgent
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training.config import TrainingConfig
from literature_ai.training.rewards import RewardTracker
from literature_ai.training.rollout_buffer import DecisionRecord, RolloutBuffer, event_to_mapping


def critic_from_bridge(payload: dict[str, Any], difficulty: float) -> CriticInput:
    critic = CriticInput(
        acting_seat=str(payload["actingSeat"]),
        phase_kind=str(payload["phaseKind"]),
        scores=(int(payload["scores"][0]), int(payload["scores"][1])),
        card_counts=tuple(int(value) for value in payload["cardCounts"]),
        hands=tuple(tuple(hand) for hand in payload["hands"]),
        true_owners=tuple(int(value) for value in payload["trueOwners"]),
        difficulty=difficulty,
    )
    critic.validate()
    return critic


def restore_events(record: DecisionRecord) -> list:
    return [
        event_from_mapping(payload, int(payload["observationIndex"]))
        for payload in record.retained_events
    ]


def score_record(
    policy: TrainablePolicy,
    record: DecisionRecord,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    observation = parse_observation(record.observation)
    candidates = [
        ActionCandidate(kind=str(payload["type"]), payload=payload) for payload in record.candidates
    ]
    encoded = policy.ownership_logits(
        [observation],
        [restore_events(record)],
        [record.difficulty / 100.0],
        device,
    )
    features = torch.tensor(record.features, dtype=torch.float32, device=device)
    ownership = torch.tensor(record.ownership, dtype=torch.float32, device=device)
    set_beliefs = torch.tensor(record.set_beliefs, dtype=torch.float32, device=device)
    return policy.score_candidates(
        observation,
        encoded["observation"][0],
        encoded["card_representations"][0],
        ownership,
        set_beliefs,
        features,
        record.difficulty / 100.0,
        candidates,
        device,
    )


def _sample_index(log_probs: torch.Tensor, rng: random.Random) -> int:
    weights = log_probs.exp().detach().cpu().tolist()
    total = sum(weights)
    if total <= 0:
        raise ValueError("policy produced no probability mass")
    draw = rng.random() * total
    cumulative = 0.0
    for index, weight in enumerate(weights):
        cumulative += weight
        if draw <= cumulative:
            return index
    return len(weights) - 1


def collect_policy_rollout(
    env: LiteratureAECEnv,
    agents: dict[str, LiteratureAgent],
    policy: TrainablePolicy,
    reward_tracker: RewardTracker,
    config: TrainingConfig,
    policy_version: str,
    rng: random.Random,
    device: torch.device,
    current_policy_seats: set[str] | None = None,
    seed: int | None = None,
) -> RolloutBuffer:
    buffer = RolloutBuffer(policy_version)
    env.reset(seed=config.seed if seed is None else seed)
    reward_tracker.reset()
    for agent in agents.values():
        agent.reset()
    decisions = 0
    policy.set_eval_mode()
    controlled = current_policy_seats or set(SEAT_IDS)
    while env.agents and decisions < config.max_decisions:
        seat = env.agent_selection
        observation_payload = env.observe(seat)
        observation = parse_observation(observation_payload, now_ms=env._status.get("nowMs", 0))
        agent = agents[seat]
        reconstruction = agent.observe(observation)
        candidates = enumerate_legal_candidates(observation)
        if not candidates:
            env.step(None)
            status = env.bridge.status()
            truncated = (not status["finished"]) and status["transitions"] >= env.max_transitions
            rewards = reward_tracker.rewards_for_transition(
                status["awardedSets"],
                bool(status["finished"]),
                status.get("winningTeamId"),
                truncated,
            )
            buffer.add_transition_rewards(rewards)
            for other in SEAT_IDS:
                agents[other].observe(env.observe(other), now_ms=status.get("nowMs", 0))
            if status["finished"] or truncated:
                buffer.terminated = bool(status["finished"])
                buffer.truncated = truncated
                break
            continue
        features = torch.tensor(reconstruction.features.values, dtype=torch.float32, device=device)
        ownership = torch.tensor(
            reconstruction.beliefs.ownership, dtype=torch.float32, device=device
        )
        set_beliefs = torch.tensor(
            reconstruction.beliefs.set_beliefs, dtype=torch.float32, device=device
        )
        with torch.no_grad():
            logits, mask = policy.score_candidates(
                observation,
                reconstruction.observation_repr.to(device),
                reconstruction.card_repr.to(device),
                ownership,
                set_beliefs,
                features,
                agent.difficulty.normalized,
                candidates,
                device,
            )
            log_probs = policy.action_log_probs(logits, mask)[0]
        selected = _sample_index(log_probs[: len(candidates)], rng)
        critic_payload = env.critic_state(seat)
        with torch.no_grad():
            value = float(
                policy.value(
                    critic_from_bridge(critic_payload, agent.difficulty.normalized),
                    device,
                )
                .detach()
                .item()
            )
        retained = tuple(event_to_mapping(event) for event in agent.memory.events)
        record = DecisionRecord(
            game_id=observation.game_id,
            seat_id=seat,
            team_id=team_of(seat),
            policy_version=policy_version,
            decision_index=decisions,
            transition_index=int(env._status.get("transitions", 0)),
            observation=observation_payload,
            memory_event_ids=agent.memory.event_ids(),
            retained_events=retained,
            forgotten_request=agent.memory.forgotten_request,
            constraints=reconstruction.beliefs.constraints.copy(),
            ownership=reconstruction.beliefs.ownership.copy(),
            set_beliefs=reconstruction.beliefs.set_beliefs.copy(),
            set_available=reconstruction.beliefs.set_available.copy(),
            features=reconstruction.features.values.copy(),
            candidates=[candidate.payload for candidate in candidates],
            action_mask=np.ones(len(candidates), dtype=bool),
            selected_index=selected,
            old_log_prob=float(log_probs[selected]),
            old_value=value,
            critic_input=critic_payload,
            difficulty=agent.difficulty.rating,
            current_policy=seat in controlled,
            sample_seed=agent.seed,
        )
        env.step(candidates[selected].payload)
        status = env.bridge.status()
        truncated = (not status["finished"]) and status["transitions"] >= env.max_transitions
        rewards = reward_tracker.rewards_for_transition(
            status["awardedSets"],
            bool(status["finished"]),
            status.get("winningTeamId"),
            truncated,
        )
        buffer.add_transition_rewards(rewards)
        record.terminated = bool(status["finished"])
        record.truncated = truncated
        with torch.no_grad():
            replay_logits, replay_mask = score_record(policy, record, device)
            replay_log_probs = policy.action_log_probs(replay_logits, replay_mask)[0]
        record.old_log_prob = float(replay_log_probs[selected])
        buffer.add(record)
        for other in SEAT_IDS:
            agents[other].observe(env.observe(other), now_ms=status.get("nowMs", 0))
        decisions += 1
        if status["finished"] or truncated:
            buffer.terminated = bool(status["finished"])
            buffer.truncated = truncated
            if truncated:
                for other in SEAT_IDS:
                    payload = env.critic_state(other)
                    with torch.no_grad():
                        buffer.bootstrap_values[other] = float(
                            policy.value(
                                critic_from_bridge(payload, agents[other].difficulty.normalized),
                                device,
                            )
                            .detach()
                            .item()
                        )
            break
    return buffer


collect_random_rollout = collect_policy_rollout
