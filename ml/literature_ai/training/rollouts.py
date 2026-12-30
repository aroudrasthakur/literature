from __future__ import annotations

import random
import time
from typing import Any, Protocol

import numpy as np
import torch

from literature_ai.contracts.actions import ActionCandidate
from literature_ai.contracts.catalog import SET_COUNT
from literature_ai.contracts.critic import CriticInput
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.events import event_from_mapping
from literature_ai.contracts.observation import parse_observation
from literature_ai.contracts.outputs import FEATURE_COUNT
from literature_ai.contracts.seats import PLAYER_COUNT, SEAT_IDS, team_of
from literature_ai.data.training_view import (
    ego_action_to_engine,
    enumerate_ego_candidates,
    parse_actor_input,
)
from literature_ai.environments.pettingzoo_env import LiteratureAECEnv
from literature_ai.inference.agent import LiteratureAgent, visible_constraints
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training.config import TrainingConfig
from literature_ai.training.policy_batch import encode_decision, score_views
from literature_ai.training.rewards import RewardTracker
from literature_ai.training.rollout_buffer import DecisionRecord, RolloutBuffer


def _constant(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


# The actor input carries no strategic features or set beliefs, so records share these.
_NO_SET_BELIEFS = _constant(np.zeros((SET_COUNT, 3), dtype=np.float32))
_NO_SETS_AVAILABLE = _constant(np.zeros(SET_COUNT, dtype=np.float32))
_NO_FEATURES = _constant(np.zeros((PLAYER_COUNT, SET_COUNT, FEATURE_COUNT), dtype=np.float32))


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
        events_to,
    )

    actor_input = parse_actor_input(record.observation)
    history = merged_actor_history(actor_input)
    vector = encode_actor_input_vector(actor_input, record.difficulty / 100.0)
    event_batch = batch_event_tensors([history], [len(history)])
    encoded = policy.transformer(
        torch.tensor(vector, dtype=torch.float32, device=device).unsqueeze(0),
        events_to(event_batch, device),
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
    inputs = {seat: env.critic_state(seat) for seat in SEAT_IDS}
    values = _values(
        policy,
        [
            critic_from_bridge(payload, agents[seat].difficulty.normalized)
            for seat, payload in inputs.items()
        ],
        device,
    )
    return dict(zip(inputs, values, strict=True)), inputs


def _values(
    policy: TrainablePolicy, critic_inputs: list[CriticInput], device: torch.device
) -> list[float]:
    with torch.no_grad():
        return policy.value_batch(critic_inputs, device).squeeze(-1).cpu().tolist()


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
    env.reset(
        seed=config.seed if seed is None else seed,
        options={"ratings": {name: agent.difficulty.rating for name, agent in agents.items()}},
    )
    reward_tracker.reset()
    _record_transitions(buffer, env, reward_tracker)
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
        candidates = enumerate_ego_candidates(actor_input["legalActions"])
        if not candidates:
            raise ContractError(f"seat {seat} was selected without a legal action")
        controller = None if controllers is None else controllers.get(seat)
        if hasattr(controller, "select"):
            acting_policy = getattr(controller, "policy", None)
        else:
            acting_policy = (seat_policies or {}).get(seat, policy)
        view = encode_decision(actor_input, candidates)
        scores = None if acting_policy is None else score_views(acting_policy, [view], device)[0]
        seat_rng = resolved_rngs[seat]
        if hasattr(controller, "select"):
            action = controller.select(observation_payload, candidates, seat_rng, scores, device)
            selected = action.selected_index
            behavior_log_prob = action.log_prob
            controller_type = action.controller_type
            policy_id = action.policy_id
            current_flag = action.current_policy
            if current_flag != (seat in controlled):
                raise ContractError("controller current-policy flag does not match seat assignment")
        elif hasattr(controller, "select_index"):
            selected = controller.select_index(observation_payload, candidates, seat_rng)
            behavior_log_prob = float(scores.log_probs[selected])
            controller_type = "legacy"
            policy_id = "legacy"
            current_flag = seat in controlled
        else:
            selected = _sample_index(scores.log_probs, seat_rng)
            behavior_log_prob = float(scores.log_probs[selected])
            controller_type = "current" if seat in controlled else "historical"
            policy_id = "current" if seat in controlled else "historical"
            current_flag = seat in controlled
        if selected < 0 or selected >= len(candidates):
            raise ContractError("controller selected an out-of-range candidate")
        if current_flag and behavior_log_prob is None:
            raise ContractError("current-policy decisions require a behavior log probability")
        # Only these decisions are trained on, so only they need a value.
        critic_payload = env.critic_state(seat) if current_flag else {}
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
                entry.get("missingLater", 0) > 0 for entry in actor_input["history"]
            ),
            constraints=visible_constraints(view.eligible),
            ownership=None if scores is None else scores.ownership,
            set_beliefs=_NO_SET_BELIEFS,
            set_available=_NO_SETS_AVAILABLE,
            features=_NO_FEATURES,
            candidates=[candidate.payload for candidate in candidates],
            action_mask=np.ones(len(candidates), dtype=bool),
            selected_index=selected,
            old_log_prob=0.0 if behavior_log_prob is None else float(behavior_log_prob),
            old_value=0.0,
            critic_input=critic_payload,
            difficulty=agent.difficulty.rating,
            current_policy=current_flag,
            sample_seed=agent.seed,
            now_ms=now_ms,
            behavior_log_prob=behavior_log_prob,
            controller_type=controller_type,
            policy_id=policy_id,
            log_prob_available=behavior_log_prob is not None,
            view=view,
        )
        try:
            env.step(ego_action_to_engine(seat, candidates[selected].payload))
        except Exception:
            buffer.illegal_action_count += 1
            raise
        _record_transitions(buffer, env, reward_tracker)
        record.terminated = env.terminations[seat]
        record.truncated = env.truncations[seat]
        buffer.add(record)
        decisions += 1
    if not env.agents:
        buffer.terminated = env.terminations["A1"]
        buffer.truncated = env.truncations["A1"]
        buffer.boundary_reason = "terminated" if buffer.terminated else "transition_cap"
        if buffer.truncated:
            values, inputs = _boundary_values(env, agents, policy, device)
            buffer.bootstrap_values = values
            buffer.bootstrap_critic_inputs = inputs
    if env.agents and not buffer.terminated and not buffer.truncated:
        buffer.truncated = True
        buffer.boundary_reason = "decision_cap"
        values, inputs = _boundary_values(env, agents, policy, device)
        buffer.bootstrap_values = values
        buffer.bootstrap_critic_inputs = inputs
    # The weights stay the same during a rollout, so all values can be computed at once.
    current = buffer.current_policy_records()
    if current:
        inputs = [
            critic_from_bridge(item.critic_input, item.difficulty / 100.0) for item in current
        ]
        for item, value in zip(current, _values(policy, inputs, device), strict=True):
            item.old_value = value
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


def _record_transitions(
    buffer: RolloutBuffer, env: LiteratureAECEnv, reward_tracker: RewardTracker
) -> None:
    """One reward row for each engine transition, so that `transition_index` counts both."""
    for status in env.transitions:
        finished = bool(status["finished"])
        rewards = reward_tracker.rewards_for_transition(
            status["awardedSets"],
            finished,
            status["winningTeamId"],
            not finished and status["transitions"] >= env.max_transitions,
        )
        buffer.add_transition_rewards(rewards)
        buffer.transition_log.append(dict(status))
        _record_engine_outcome(buffer, status)
        buffer.public_log.append(
            {
                key: status[key]
                for key in (
                    "latestRequest",
                    "awardedSets",
                    "currentPublicEvent",
                    "phaseKind",
                    "finished",
                    "winningTeamId",
                    "scores",
                )
            }
        )
        buffer.timeout_count = int(status["timeouts"])
    if buffer.transition_count != env.state()["transitions"]:
        raise ContractError("rewards and engine transitions do not line up")


def _record_engine_outcome(buffer: RolloutBuffer, status: dict[str, Any]) -> None:
    awards = status.get("awardedSets") or []
    buffer.final_scores = {
        "A": sum(1 for award in awards if award.get("winningTeamId") == "A"),
        "B": sum(1 for award in awards if award.get("winningTeamId") == "B"),
    }
    if status.get("finished"):
        buffer.winning_team_id = status.get("winningTeamId")


collect_random_rollout = collect_policy_rollout
