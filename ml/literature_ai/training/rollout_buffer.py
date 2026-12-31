from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.events import ObservedEvent
from literature_ai.contracts.version import FEATURE_SCHEMA_VERSION, MEMORY_SCHEMA_VERSION
from literature_ai.data.encoding import EncodedView

if TYPE_CHECKING:
    from literature_ai.training.policy_batch import RolloutEncoding

ROLLOUT_SCHEMA_VERSION = 1
LOG_PROB_TOLERANCE = 1e-5


def event_to_mapping(event: ObservedEvent) -> dict[str, Any]:
    return {
        "eventId": event.event_id,
        "observedRevision": event.observed_revision,
        "observationIndex": event.observation_index,
        "eventType": event.event_type,
        "cardId": event.card_id,
        "setId": event.set_id,
        "requesterId": event.requester_id,
        "targetId": event.target_id,
        "actorId": event.actor_id,
        "requestSucceeded": event.request_succeeded,
        "observedTurnId": event.observed_turn_id,
    }


@dataclass
class DecisionRecord:
    game_id: str
    seat_id: str
    team_id: str
    policy_version: str
    decision_index: int
    transition_index: int
    observation: dict[str, Any]
    memory_event_ids: tuple[str, ...]
    retained_events: tuple[dict[str, Any], ...]
    forgotten_request: bool
    constraints: np.ndarray
    # None when a random seat acted, because no network looked at the decision.
    ownership: np.ndarray | None
    set_beliefs: np.ndarray
    set_available: np.ndarray
    features: np.ndarray
    candidates: list[dict[str, Any]]
    action_mask: np.ndarray
    selected_index: int
    old_log_prob: float
    old_value: float
    critic_input: dict[str, Any]
    rewards: list[float] = field(default_factory=list)
    terminated: bool = False
    truncated: bool = False
    difficulty: int = 100
    current_policy: bool = True
    feature_schema_version: int = FEATURE_SCHEMA_VERSION
    memory_schema_version: int = MEMORY_SCHEMA_VERSION
    sample_seed: int = 0
    now_ms: int = 0
    behavior_log_prob: float | None = None
    controller_type: str = "current"
    policy_id: str = "current"
    log_prob_available: bool = True
    # The observation, history and legal actions as arrays, encoded once.
    view: EncodedView | None = None
    # Transient actor inputs; never part of a training checkpoint.
    rollout_encoding: RolloutEncoding | None = field(default=None, repr=False, compare=False)


class RolloutBuffer:
    def __init__(self, policy_version: str) -> None:
        self.schema_version = ROLLOUT_SCHEMA_VERSION
        self.policy_version = policy_version
        self.records: list[DecisionRecord] = []
        self.transition_rewards: list[dict[str, float]] = []
        self.terminated = False
        self.truncated = False
        self.boundary_reason: str | None = None
        self.bootstrap_values: dict[str, float] = {}
        self.bootstrap_critic_inputs: dict[str, dict[str, Any]] = {}
        self.transition_log: list[dict[str, Any]] = []
        self.winning_team_id: str | None = None
        self.final_scores: dict[str, int] = {"A": 0, "B": 0}
        self.timeout_count: int = 0
        self.illegal_action_count: int = 0
        self.match_difficulties: dict[str, int] = {}
        self.public_log: list[dict[str, Any]] = []
        self.retained_memory_sizes: dict[str, int] = {}
        # Share of the public events that a seat still remembers at the end.
        self.memory_retention: dict[str, float] = {}

    @property
    def transition_count(self) -> int:
        return len(self.transition_rewards)

    def add(self, record: DecisionRecord) -> None:
        if record.policy_version != self.policy_version:
            raise ContractError("rollout policy version does not match the frozen snapshot")
        if record.selected_index < 0 or record.selected_index >= len(record.candidates):
            raise ContractError("selected candidate index is out of range")
        if not bool(record.action_mask[record.selected_index]):
            raise ContractError("selected action is masked")
        if tuple(event["eventId"] for event in record.retained_events) != record.memory_event_ids:
            raise ContractError("retained memory realization does not match stored event ids")
        self.records.append(record)

    def add_transition_rewards(self, rewards: dict[str, float]) -> None:
        self.transition_rewards.append(dict(rewards))

    def current_policy_records(self) -> list[DecisionRecord]:
        return [record for record in self.records if record.current_policy]

    def trajectories(self) -> dict[str, list[DecisionRecord]]:
        grouped: dict[str, list[DecisionRecord]] = {}
        for record in self.records:
            grouped.setdefault(record.seat_id, []).append(record)
        return grouped
