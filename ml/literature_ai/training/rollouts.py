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
from literature_ai.data.training_view import (
    ego_action_to_engine,
    enumerate_ego_candidates,
    parse_actor_input,
)
from literature_ai.contracts.seats import SEAT_IDS, team_of
from literature_ai.environments.pettingzoo_env import LiteratureAECEnv
from literature_ai.inference.agent import LiteratureAgent
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training.config import TrainingConfig
from literature_ai.training.rewards import RewardTracker
from literature_ai.training.rollout_buffer import DecisionRecord, RolloutBuffer, event_to_mapping


class LegacySeatController(Protocol):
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
    candidates = [
        ActionCandidate(kind=str(payload["type"]), payload=payload) for payload in record.candidates
    ]
    if "table" in record.observation and "playerId" not in record.observation:
        return _score_actor_record(policy, record, candidates, device)
    observation = parse_observation(record.observation, now_ms=record.now_ms)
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


def _score_actor_record(
    policy: TrainablePolicy,
    record: DecisionRecord,
    candidates: list[ActionCandidate],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    from literature_ai.contracts.observation import PHASES
    from literature_ai.data.training_view import merged_actor_history
    from literature_ai.models.actor import encode_candidate
    from literature_ai.models.embeddings import (
        PHASE_INDEX,
        batch_event_tensors,
        encode_actor_input_vector,
    )

    actor_input = parse_actor_input(record.observation)
    history = merged_actor_history(actor_input)
    vector = encode_actor_input_vector(actor_input, record.difficulty / 100.0)
    event_batch = batch_event_tensors([history], [len(history)])
    event_batch = {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in event_batch.items()
    }
    encoded = policy.transformer(
        torch.tensor(vector, dtype=torch.float32, device=device).unsqueeze(0),
        event_batch,
    )
    features = torch.tensor(record.features, dtype=torch.float32, device=device)
    scores = torch.tensor(
        [
            actor_input["table"]["scores"]["own"] / 5.0,
            actor_input["table"]["scores"]["opponent"] / 5.0,
        ],
        dtype=torch.float32,
        device=device,
    )
    candidate_repr = torch.stack(
        [
            encode_candidate(candidate, features.cpu(), scores.cpu()).to(device)
            for candidate in candidates
        ]
    ).unsqueeze(0)
    mask = torch.ones(1, len(candidates), dtype=torch.bool, device=device)
    phase = torch.zeros(1, len(PHASES), dtype=torch.float32, device=device)
    phase[0, PHASE_INDEX[actor_input["table"]["phase"]["kind"]]] = 1.0
    logits = policy.actor(
        encoded["observation"],
        encoded["card_representations"],
        torch.tensor(record.ownership, dtype=torch.float32, device=device).unsqueeze(0),
        torch.tensor(record.set_beliefs, dtype=torch.float32, device=device).unsqueeze(0),
        features.unsqueeze(0),
        phase,
        scores.unsqueeze(0),
        torch.tensor([[record.difficulty / 100.0]], dtype=torch.float32, device=device),
        candidate_repr,
        mask,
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
    controllers: dict[str, Any] | None = None,
    seat_policies: dict[str, TrainablePolicy] | None = None,
    deadline: float | None = None,
    seat_rngs: dict[str, random.Random] | None = None,
    allow_zero_current: bool = False,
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
    controlled = set(SEAT_IDS) if current_policy_seats is None else set(current_policy_seats)
    if not controlled and not allow_zero_current:
        raise ContractError("training rollout has no current-policy seats")
    resolved_rngs = seat_rngs or {
        seat: random.Random(rng.randint(0, 2**31 - 1)) for seat in SEAT_IDS
    }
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
        observation_payload = env.actor_input(seat)
        actor_input = parse_actor_input(observation_payload)
        agent = agents[seat]
        reconstruction = agent.observe_actor_input(actor_input)
        candidates = enumerate_ego_candidates(actor_input["legalActions"])
        observation = None
        if not candidates:
            env.step(None)
            buffer.timeout_count += 1
            status = env.bridge.status()
            truncated = (not status["finished"]) and status["transitions"] >= env.max_transitions
            rewards = reward_tracker.rewards_for_transition(
                status["awardedSets"],
                bool(status["finished"]),
                status.get("winningTeamId"),
                truncated,
            )
            buffer.add_transition_rewards(rewards)
            buffer.transition_log.append(dict(status))
            _record_engine_outcome(buffer, status)
            _record_public_snapshot(buffer, env, status)
            for other in SEAT_IDS:
                agents[other].observe_actor_input(env.actor_input(other))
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
        pending = DecisionRecord(
            game_id=str(env._status.get("gameId", "")),
            seat_id=seat,
            team_id=team_of(seat),
            policy_version="pending",
            decision_index=decisions,
            transition_index=int(env._status.get("transitions", 0)),
            observation=observation_payload,
            memory_event_ids=(),
            retained_events=(),
            forgotten_request=False,
            constraints=reconstruction.beliefs.constraints.copy(),
            ownership=reconstruction.beliefs.ownership.copy(),
            set_beliefs=reconstruction.beliefs.set_beliefs.copy(),
            set_available=reconstruction.beliefs.set_available.copy(),
            features=reconstruction.features.values.copy(),
            candidates=[candidate.payload for candidate in candidates],
            action_mask=np.ones(len(candidates), dtype=bool),
            selected_index=0,
            old_log_prob=0.0,
            old_value=0.0,
            critic_input={},
            difficulty=agent.difficulty.rating,
            current_policy=True,
            sample_seed=agent.seed,
            now_ms=now_ms,
            behavior_log_prob=0.0,
            controller_type="pending",
            policy_id="pending",
            log_prob_available=True,
        )
        with torch.no_grad():
            logits, mask = _score_actor_record(acting_policy, pending, candidates, device)
            log_probs = acting_policy.action_log_probs(logits, mask)[0]
        if (~mask[0, : len(candidates)]).any():
            raise ContractError("legal candidate mask unexpectedly hid a legal action")
        seat_rng = resolved_rngs[seat]
        controller = None if controllers is None else controllers.get(seat)
        if controller is not None and hasattr(controller, "select"):
            action = controller.select(
                observation_payload, candidates, seat_rng, reconstruction, device
            )
            selected = action.selected_index
            behavior_log_prob = action.log_prob
            controller_type = action.controller_type
            policy_id = action.policy_id
            current_flag = action.current_policy
            if current_flag != (seat in controlled):
                raise ContractError("controller current-policy flag does not match seat assignment")
        elif controller is not None and hasattr(controller, "select_index"):
            selected = controller.select_index(observation_payload, candidates, seat_rng)
            behavior_log_prob = float(log_probs[selected])
            controller_type = "legacy"
            policy_id = "legacy"
            current_flag = seat in controlled
        else:
            selected = _sample_index(log_probs[: len(candidates)], seat_rng)
            behavior_log_prob = float(log_probs[selected])
            controller_type = "current" if seat in controlled else "historical"
            policy_id = "current" if seat in controlled else "historical"
            current_flag = seat in controlled
        if selected < 0 or selected >= len(candidates):
            raise ContractError("controller selected an out-of-range candidate")
        if current_flag and behavior_log_prob is None:
            raise ContractError("current-policy decisions require a behavior log probability")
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
        stored_log_prob = 0.0 if behavior_log_prob is None else float(behavior_log_prob)
        record = DecisionRecord(
            game_id=str(env._status.get("gameId", "")),
            seat_id=seat,
            team_id=team_of(seat),
            policy_version=policy_version,
            decision_index=decisions,
            transition_index=int(env._status.get("transitions", 0)),
            observation=observation_payload,
            memory_event_ids=(),
            retained_events=(),
            forgotten_request=any(
                entry.get("missingLater", 0) > 0
                for entry in actor_input["history"]
            ),
            constraints=reconstruction.beliefs.constraints.copy(),
            ownership=reconstruction.beliefs.ownership.copy(),
            set_beliefs=reconstruction.beliefs.set_beliefs.copy(),
            set_available=reconstruction.beliefs.set_available.copy(),
            features=reconstruction.features.values.copy(),
            candidates=[candidate.payload for candidate in candidates],
            action_mask=np.ones(len(candidates), dtype=bool),
            selected_index=selected,
            old_log_prob=stored_log_prob,
            old_value=value,
            critic_input=critic_payload,
            difficulty=agent.difficulty.rating,
            current_policy=current_flag,
            sample_seed=agent.seed,
            now_ms=now_ms,
            behavior_log_prob=behavior_log_prob,
            controller_type=controller_type,
            policy_id=policy_id,
            log_prob_available=behavior_log_prob is not None,
        )
        try:
            env.step(ego_action_to_engine(seat, candidates[selected].payload))
        except Exception:
            buffer.illegal_action_count += 1
            raise
        status = env.bridge.status()
        truncated = (not status["finished"]) and status["transitions"] >= env.max_transitions
        rewards = reward_tracker.rewards_for_transition(
            status["awardedSets"],
            bool(status["finished"]),
            status.get("winningTeamId"),
            truncated,
        )
        buffer.add_transition_rewards(rewards)
        buffer.transition_log.append(dict(status))
        _record_engine_outcome(buffer, status)
        _record_public_snapshot(buffer, env, status)
        record.terminated = bool(status["finished"])
        record.truncated = truncated
        buffer.add(record)
        for other in SEAT_IDS:
            agents[other].observe_actor_input(env.actor_input(other))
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
    buffer.match_difficulties = {
        seat: agents[seat].difficulty.rating for seat in SEAT_IDS if seat in agents
    }
    buffer.retained_memory_sizes = {
        seat: len(agents[seat].memory.events) for seat in SEAT_IDS if seat in agents
    }
    buffer.forgetting_passes = {
        seat: agents[seat].memory.forgetting_passes for seat in SEAT_IDS if seat in agents
    }
    return buffer


def _record_public_snapshot(
    buffer: RolloutBuffer,
    env: LiteratureAECEnv,
    status: dict[str, Any],
) -> None:
    observation = env.observe("A1")
    public = observation.get("public", {})
    buffer.public_log.append(
        {
            "latestRequest": public.get("latestRequest"),
            "awardedSets": list(status.get("awardedSets") or public.get("awardedSets") or []),
            "currentPublicEvent": public.get("currentPublicEvent"),
            "phaseKind": status.get("phaseKind"),
            "finished": status.get("finished"),
            "winningTeamId": status.get("winningTeamId"),
            "scores": public.get("scores"),
        }
    )


def _record_engine_outcome(buffer: RolloutBuffer, status: dict[str, Any]) -> None:
    awards = status.get("awardedSets") or []
    buffer.final_scores = {
        "A": sum(1 for award in awards if award.get("winningTeamId") == "A"),
        "B": sum(1 for award in awards if award.get("winningTeamId") == "B"),
    }
    if status.get("finished"):
        buffer.winning_team_id = status.get("winningTeamId")


collect_random_rollout = collect_policy_rollout
