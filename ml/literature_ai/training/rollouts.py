from __future__ import annotations

import random
import time
from typing import Any, Protocol

import numpy as np
import torch

from literature_ai.contracts.actions import ActionCandidate, enumerate_legal_candidates
from literature_ai.contracts.critic import CriticInput
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.events import event_from_mapping
from literature_ai.contracts.observation import parse_observation
from literature_ai.contracts.seats import SEAT_IDS, team_of
from literature_ai.environments.pettingzoo_env import LiteratureAECEnv
from literature_ai.inference.agent import LiteratureAgent
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training.config import TrainingConfig
from literature_ai.training.rewards import RewardTracker
from literature_ai.training.rollout_buffer import DecisionRecord, RolloutBuffer, event_to_mapping


class SeatController(Protocol):
    def select_index(
        self,
        observation_payload: dict[str, Any],
        candidates: list[ActionCandidate],
        rng: random.Random,
    ) -> int: ...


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
    observation = parse_observation(record.observation, now_ms=record.now_ms)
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
    logits, mask = policy.score_candidates(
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
    stored_mask = torch.tensor(record.action_mask, dtype=torch.bool, device=device).unsqueeze(0)
    if stored_mask.shape != mask.shape or not torch.equal(stored_mask, mask):
        raise ContractError("replayed action mask does not match the stored behavior mask")
    return logits, mask


def _sample_index(log_probs: torch.Tensor, rng: random.Random) -> int:
    weights = log_probs.exp().detach().cpu().tolist()
    if any(weight < 0 or not np.isfinite(weight) for weight in weights):
        raise ContractError("policy produced invalid action probabilities")
    total = sum(weights)
    if total <= 0:
        raise ContractError("policy produced no probability mass")
    draw = rng.random() * total
    cumulative = 0.0
    for index, weight in enumerate(weights):
        cumulative += weight
        if draw <= cumulative:
            return index
    return len(weights) - 1


def _boundary_values(
    env: LiteratureAECEnv,
    agents: dict[str, LiteratureAgent],
    policy: TrainablePolicy,
    device: torch.device,
) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    values: dict[str, float] = {}
    inputs: dict[str, dict[str, Any]] = {}
    for seat in SEAT_IDS:
        payload = env.critic_state(seat)
        inputs[seat] = payload
        with torch.no_grad():
            values[seat] = float(
                policy.value(
                    critic_from_bridge(payload, agents[seat].difficulty.normalized),
                    device,
                )
                .detach()
                .item()
            )
    return values, inputs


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
    controllers: dict[str, SeatController] | None = None,
    seat_policies: dict[str, TrainablePolicy] | None = None,
    deadline: float | None = None,
) -> RolloutBuffer:
    buffer = RolloutBuffer(policy_version)
    env.reset(seed=config.seed if seed is None else seed)
    reward_tracker.reset()
    for agent in agents.values():
        agent.reset()
    decisions = 0
    policy.set_eval_mode()
    if seat_policies:
        for frozen in seat_policies.values():
            frozen.set_eval_mode()
    controlled = current_policy_seats or set(SEAT_IDS)
    while env.agents and decisions < config.max_decisions:
        if deadline is not None and time.time() > deadline:
            buffer.truncated = True
            buffer.boundary_reason = "wall_clock"
            values, inputs = _boundary_values(env, agents, policy, device)
            buffer.bootstrap_values = values
            buffer.bootstrap_critic_inputs = inputs
            break
        seat = env.agent_selection
        now_ms = int(env._status.get("nowMs", 0))
        observation_payload = env.observe(seat)
        observation = parse_observation(observation_payload, now_ms=now_ms)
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
                buffer.boundary_reason = "terminated" if status["finished"] else "transition_cap"
                if truncated:
                    values, inputs = _boundary_values(env, agents, policy, device)
                    buffer.bootstrap_values = values
                    buffer.bootstrap_critic_inputs = inputs
                break
            continue
        features = torch.tensor(reconstruction.features.values, dtype=torch.float32, device=device)
        ownership = torch.tensor(
            reconstruction.beliefs.ownership, dtype=torch.float32, device=device
        )
        set_beliefs = torch.tensor(
            reconstruction.beliefs.set_beliefs, dtype=torch.float32, device=device
        )
        acting_policy = policy if not seat_policies else seat_policies.get(seat, policy)
        with torch.no_grad():
            logits, mask = acting_policy.score_candidates(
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
            log_probs = acting_policy.action_log_probs(logits, mask)[0]
        if (~mask[0, : len(candidates)]).any():
            raise ContractError("legal candidate mask unexpectedly hid a legal action")
        if controllers and seat in controllers:
            selected = controllers[seat].select_index(observation_payload, candidates, rng)
        else:
            selected = _sample_index(log_probs[: len(candidates)], rng)
        if selected < 0 or selected >= len(candidates):
            raise ContractError("controller selected an out-of-range candidate")
        critic_payload = env.critic_state(seat)
        with torch.no_grad():
            value = float(
                acting_policy.value(
                    critic_from_bridge(critic_payload, agent.difficulty.normalized),
                    device,
                )
                .detach()
                .item()
            )
        retained = tuple(event_to_mapping(event) for event in agent.memory.events)
        behavior_log_prob = float(log_probs[selected])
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
            old_log_prob=behavior_log_prob,
            old_value=value,
            critic_input=critic_payload,
            difficulty=agent.difficulty.rating,
            current_policy=seat in controlled,
            sample_seed=agent.seed,
            now_ms=now_ms,
            behavior_log_prob=behavior_log_prob,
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
        buffer.add(record)
        for other in SEAT_IDS:
            agents[other].observe(env.observe(other), now_ms=status.get("nowMs", 0))
        decisions += 1
        if status["finished"] or truncated:
            buffer.terminated = bool(status["finished"])
            buffer.truncated = truncated
            buffer.boundary_reason = "terminated" if status["finished"] else "transition_cap"
            if truncated:
                values, inputs = _boundary_values(env, agents, policy, device)
                buffer.bootstrap_values = values
                buffer.bootstrap_critic_inputs = inputs
            break
    if env.agents and not buffer.terminated and not buffer.truncated:
        buffer.truncated = True
        buffer.boundary_reason = "decision_cap"
        values, inputs = _boundary_values(env, agents, policy, device)
        buffer.bootstrap_values = values
        buffer.bootstrap_critic_inputs = inputs
    return buffer


collect_random_rollout = collect_policy_rollout
