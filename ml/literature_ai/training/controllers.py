from __future__ import annotations

import math
import random
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Protocol

import torch

from literature_ai.contracts.actions import ActionCandidate
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.observation import AuthorizedObservation
from literature_ai.models.trainable import TrainablePolicy


@dataclass(frozen=True)
class ActionResult:
    seat_id: str
    selected_index: int
    policy_id: str
    policy_version: str
    controller_type: str
    difficulty: int
    log_prob: float | None
    current_policy: bool


class SeatController(Protocol):
    def select(
        self,
        observation: AuthorizedObservation | dict[str, Any],
        candidates: list[ActionCandidate],
        rng: random.Random,
        reconstruction: Any,
        device: torch.device,
    ) -> ActionResult: ...


class RandomLegalController:
    def __init__(self, seat_id: str, difficulty: int, policy_id: str = "random-legal") -> None:
        self.seat_id = seat_id
        self.difficulty = difficulty
        self.policy_id = policy_id

    def select(
        self,
        observation: AuthorizedObservation | dict[str, Any],
        candidates: list[ActionCandidate],
        rng: random.Random,
        reconstruction: Any,
        device: torch.device,
    ) -> ActionResult:
        del observation, reconstruction, device
        if not candidates:
            raise ContractError("random agent received an empty candidate list")
        index = rng.randrange(len(candidates))
        return ActionResult(
            seat_id=self.seat_id,
            selected_index=index,
            policy_id=self.policy_id,
            policy_version="uniform-random",
            controller_type="random",
            difficulty=self.difficulty,
            log_prob=-math.log(len(candidates)),
            current_policy=False,
        )


class NeuralPolicyController:
    def __init__(
        self,
        seat_id: str,
        policy: TrainablePolicy,
        difficulty: int,
        policy_id: str,
        policy_version: str,
        controller_type: str,
        current_policy: bool,
    ) -> None:
        self.seat_id = seat_id
        self.policy = policy
        self.difficulty = difficulty
        self.policy_id = policy_id
        self.policy_version = policy_version
        self.controller_type = controller_type
        self.current_policy = current_policy

    def select(
        self,
        observation: AuthorizedObservation | dict[str, Any],
        candidates: list[ActionCandidate],
        rng: random.Random,
        reconstruction: Any,
        device: torch.device,
    ) -> ActionResult:
        with torch.no_grad():
            if isinstance(observation, dict):
                from literature_ai.contracts.observation import PHASES
                from literature_ai.data.training_view import parse_actor_input
                from literature_ai.models.actor import encode_candidate
                from literature_ai.models.embeddings import PHASE_INDEX

                actor_input = parse_actor_input(observation)
                features = torch.tensor(
                    reconstruction.features.values, dtype=torch.float32, device=device
                )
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
                logits = self.policy.actor(
                    reconstruction.observation_repr.to(device),
                    reconstruction.card_repr.to(device),
                    torch.tensor(
                        reconstruction.beliefs.ownership, dtype=torch.float32, device=device
                    ).unsqueeze(0),
                    torch.tensor(
                        reconstruction.beliefs.set_beliefs, dtype=torch.float32, device=device
                    ).unsqueeze(0),
                    features.unsqueeze(0),
                    phase,
                    scores.unsqueeze(0),
                    torch.tensor([[self.difficulty / 100.0]], dtype=torch.float32, device=device),
                    candidate_repr,
                    mask,
                )
            else:
                logits, mask = self.policy.score_candidates(
                    observation,
                    reconstruction.observation_repr.to(device),
                    reconstruction.card_repr.to(device),
                    torch.tensor(
                        reconstruction.beliefs.ownership, dtype=torch.float32, device=device
                    ),
                    torch.tensor(
                        reconstruction.beliefs.set_beliefs, dtype=torch.float32, device=device
                    ),
                    torch.tensor(
                        reconstruction.features.values, dtype=torch.float32, device=device
                    ),
                    self.difficulty / 100.0,
                    candidates,
                    device,
                )
            log_probs = self.policy.action_log_probs(logits, mask)[0]
        weights = log_probs[: len(candidates)].exp().detach().cpu().tolist()
        total = sum(weights)
        if total <= 0:
            raise ContractError("policy produced no probability mass")
        draw = rng.random() * total
        cumulative = 0.0
        selected = len(candidates) - 1
        for index, weight in enumerate(weights):
            cumulative += weight
            if draw <= cumulative:
                selected = index
                break
        return ActionResult(
            seat_id=self.seat_id,
            selected_index=selected,
            policy_id=self.policy_id,
            policy_version=self.policy_version,
            controller_type=self.controller_type,
            difficulty=self.difficulty,
            log_prob=float(log_probs[selected]),
            current_policy=self.current_policy,
        )


class PolicyCache:
    def __init__(self, capacity: int = 4) -> None:
        if capacity < 1:
            raise ContractError("policy cache capacity must be positive")
        self.capacity = capacity
        self._items: OrderedDict[str, TrainablePolicy] = OrderedDict()
        self._pinned: set[str] = set()

    def pin(self, key: str) -> None:
        self._pinned.add(key)

    def unpin_all(self) -> None:
        self._pinned.clear()

    def get(self, key: str) -> TrainablePolicy | None:
        policy = self._items.get(key)
        if policy is not None:
            self._items.move_to_end(key)
        return policy

    def put(self, key: str, policy: TrainablePolicy) -> None:
        self._items[key] = policy
        self._items.move_to_end(key)
        self._evict()

    def _evict(self) -> None:
        while len(self._items) > self.capacity:
            for key in list(self._items):
                if key not in self._pinned:
                    del self._items[key]
                    break
            else:
                break
