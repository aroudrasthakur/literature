from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.events import ObservedEvent
from literature_ai.contracts.memory import MemoryConfig
from literature_ai.contracts.observation import AuthorizedObservation, parse_observation
from literature_ai.contracts.outputs import BeliefOutput, StrategicFeatures
from literature_ai.features.strategic import extract_strategic_features
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.reasoning.beliefs import reconstruct_beliefs
from literature_ai.reasoning.deduction import deduce_constraints


@dataclass(frozen=True)
class RetainedDecisionInput:
    observation: AuthorizedObservation
    retained_events: tuple[ObservedEvent, ...]
    difficulty: int
    forgotten_request: bool = False
    now_ms: int = 0
    sample_seed: int = 0
    memory_config: MemoryConfig | None = None
    observation_index: int | None = None

    def validate(self) -> None:
        if self.difficulty < 0 or self.difficulty > 100:
            raise ContractError("difficulty rating must be between 0 and 100")
        previous = -1
        for event in self.retained_events:
            event.validate()
            if event.observation_index < previous:
                raise ContractError("retained evidence is not in original event order")
            previous = event.observation_index
            if (
                self.observation_index is not None
                and event.observation_index > self.observation_index
            ):
                raise ContractError("retained evidence contains a future event")
        leaked = {"hands", "trueOwners", "hiddenHands"}
        if leaked.intersection(getattr(self.observation, "__dict__", {})):
            raise ContractError("reconstruction input contains privileged keys")


@dataclass
class StatelessReconstruction:
    beliefs: BeliefOutput
    features: StrategicFeatures
    observation_repr: torch.Tensor
    card_repr: torch.Tensor
    logits: torch.Tensor
    retained_event_ids: tuple[str, ...]
    constraints: np.ndarray


def parse_retained_input(
    observation_payload: dict[str, Any] | AuthorizedObservation,
    retained_events: list[ObservedEvent] | tuple[ObservedEvent, ...],
    difficulty: int,
    forgotten_request: bool = False,
    now_ms: int = 0,
    sample_seed: int = 0,
    observation_index: int | None = None,
    memory_config: MemoryConfig | None = None,
) -> RetainedDecisionInput:
    observation = (
        observation_payload
        if isinstance(observation_payload, AuthorizedObservation)
        else parse_observation(observation_payload, now_ms=now_ms)
    )
    snapshot = RetainedDecisionInput(
        observation=observation,
        retained_events=tuple(retained_events),
        difficulty=difficulty,
        forgotten_request=forgotten_request,
        now_ms=now_ms,
        sample_seed=sample_seed,
        memory_config=memory_config,
        observation_index=observation_index,
    )
    snapshot.validate()
    return snapshot


def reconstruct_from_retained(
    policy: TrainablePolicy,
    snapshot: RetainedDecisionInput,
    device: torch.device,
) -> StatelessReconstruction:
    snapshot.validate()
    events = list(snapshot.retained_events)
    constraints = deduce_constraints(
        snapshot.observation,
        events,
        snapshot.forgotten_request,
    )
    encoded = policy.ownership_logits(
        [snapshot.observation],
        [events],
        [snapshot.difficulty / 100.0],
        device,
    )
    logits = encoded["ownership_logits"][0].detach().cpu().numpy()
    beliefs = reconstruct_beliefs(
        snapshot.observation,
        constraints,
        logits=logits,
        sample_seed=snapshot.sample_seed,
    )
    features = extract_strategic_features(
        snapshot.observation,
        beliefs,
        events,
        current_index=len(events),
        history_complete=not snapshot.forgotten_request,
    )
    return StatelessReconstruction(
        beliefs=beliefs,
        features=features,
        observation_repr=encoded["observation"][0],
        card_repr=encoded["card_representations"][0],
        logits=encoded["ownership_logits"][0],
        retained_event_ids=tuple(event.event_id for event in events),
        constraints=constraints.matrix.copy(),
    )
