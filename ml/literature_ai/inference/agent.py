from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from literature_ai.contracts.actions import ActionCandidate, enumerate_legal_candidates
from literature_ai.contracts.critic import CriticInput
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.memory import DifficultyConfig, MemoryConfig
from literature_ai.contracts.observation import PHASES, AuthorizedObservation, parse_observation
from literature_ai.contracts.outputs import FEATURE_COUNT, BeliefOutput, StrategicFeatures
from literature_ai.contracts.seats import PLAYER_COUNT
from literature_ai.data.training_view import (
    eligible_owners,
    enumerate_ego_candidates,
    merged_actor_history,
    parse_actor_input,
)
from literature_ai.features.strategic import diagnostic_matrices, extract_strategic_features
from literature_ai.memory.store import SeatMemory
from literature_ai.models.actor import (
    ActorNetwork,
    encode_candidate,
    masked_action_distribution,
    select_action,
)
from literature_ai.models.checkpoint import load_checkpoint, save_checkpoint
from literature_ai.models.config import ModelConfig
from literature_ai.models.critic import CriticNetwork, encode_critic_input
from literature_ai.models.embeddings import (
    PHASE_INDEX,
    batch_event_tensors,
    encode_actor_input_vector,
    encode_observation_vector,
    events_to,
)
from literature_ai.models.transformer import OwnershipTransformer
from literature_ai.reasoning.beliefs import reconstruct_beliefs
from literature_ai.reasoning.constraints import CONFIRMED, IMPOSSIBLE, POSSIBLE
from literature_ai.reasoning.deduction import deduce_constraints
from literature_ai.reasoning.ownership_projection import project_ownership


@dataclass
class Reconstruction:
    beliefs: BeliefOutput
    features: StrategicFeatures
    observation_repr: torch.Tensor
    card_repr: torch.Tensor
    logits: torch.Tensor
    diagnostics: dict[str, np.ndarray]


def visible_constraints(eligible: np.ndarray) -> np.ndarray:
    constraints = np.where(eligible, POSSIBLE, IMPOSSIBLE).astype(np.int8)
    constraints[eligible & (eligible.sum(axis=-1, keepdims=True) == 1)] = CONFIRMED
    return constraints


class LiteratureAgent:
    def __init__(
        self,
        seat_id: str,
        difficulty: int,
        seed: int,
        transformer: OwnershipTransformer,
        actor: ActorNetwork,
        critic: CriticNetwork,
        config: ModelConfig,
        memory_config: MemoryConfig | None = None,
    ) -> None:
        self.seat_id = seat_id
        self.difficulty = DifficultyConfig(difficulty)
        self.difficulty.validate()
        self.seed = seed
        self.transformer = transformer
        self.actor = actor
        self.critic = critic
        self.config = config
        self.memory = SeatMemory(seat_id, self.difficulty, seed, memory_config)
        self._last_reconstruction: Reconstruction | None = None
        self._last_key: tuple[str, int, int] | None = None
        self._last_actor_input: dict[str, Any] | None = None
        self.transformer.eval()
        self.actor.eval()
        self.critic.eval()

    @classmethod
    def create(
        cls,
        seat_id: str,
        difficulty: int,
        seed: int,
        config: ModelConfig | None = None,
    ) -> LiteratureAgent:
        model_config = config or ModelConfig()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            transformer = OwnershipTransformer(model_config)
            actor = ActorNetwork(model_config)
            critic = CriticNetwork(model_config)
        return cls(
            seat_id=seat_id,
            difficulty=difficulty,
            seed=seed,
            transformer=transformer,
            actor=actor,
            critic=critic,
            config=model_config,
        )

    @property
    def device(self) -> torch.device:
        """Where the shared networks are. Inputs are moved there once they are complete."""
        return self.transformer.empty_history.device

    def _encode(self, vector: np.ndarray, events: list) -> dict[str, torch.Tensor]:
        device = self.device
        batch = batch_event_tensors([events], [len(events)])
        with torch.no_grad():
            return self.transformer(
                torch.from_numpy(vector).unsqueeze(0).to(device), events_to(batch, device)
            )

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.seed = seed
        self.memory = SeatMemory(
            self.seat_id,
            self.difficulty,
            self.seed,
            self.memory.config,
        )
        self._last_reconstruction = None
        self._last_key = None

    def observe_actor_input(self, payload: dict[str, Any]) -> Reconstruction:
        actor_input = parse_actor_input(payload)
        history = merged_actor_history(actor_input)
        vector = encode_actor_input_vector(actor_input, self.difficulty.normalized)
        encoded = self._encode(vector, history)
        eligible = eligible_owners(actor_input)
        eligibility = torch.as_tensor(
            eligible, device=encoded["ownership_logits"].device
        ).unsqueeze(0)
        ownership = project_ownership(encoded["ownership_logits"], eligibility)[0].cpu().numpy()
        reconstruction = Reconstruction(
            beliefs=BeliefOutput(
                ownership=ownership,
                constraints=visible_constraints(eligible),
                set_beliefs=np.zeros((9, 3), dtype=np.float32),
                set_available=np.zeros(9, dtype=np.float32),
                resolved_mask=~eligible.any(axis=-1),
                relational=(),
                contradictions=(),
            ),
            features=StrategicFeatures(
                schema_version=2,
                values=np.zeros((PLAYER_COUNT, 9, FEATURE_COUNT), dtype=np.float32),
                available=np.zeros((PLAYER_COUNT, 9, FEATURE_COUNT), dtype=bool),
            ),
            observation_repr=encoded["observation"],
            card_repr=encoded["card_representations"],
            logits=encoded["ownership_logits"],
            diagnostics={},
        )
        self._last_reconstruction = reconstruction
        self._last_actor_input = actor_input
        return reconstruction

    def observe(
        self, payload: dict[str, Any] | AuthorizedObservation, now_ms: int = 0
    ) -> Reconstruction:
        observation = (
            payload
            if isinstance(payload, AuthorizedObservation)
            else parse_observation(payload, now_ms=now_ms)
        )
        if observation.player_id != self.seat_id:
            raise ContractError("agent received an observation for a different seat")
        key = (observation.game_id, observation.revision, observation.phase_id)
        if key == self._last_key and self._last_reconstruction is not None:
            return self._last_reconstruction
        self.memory.ingest_observation(observation)
        preliminary = self._reconstruct(observation)
        evicted = self.memory.apply_forgetting_pass(
            observation,
            key,
            preliminary.beliefs.set_beliefs,
            preliminary.beliefs.set_available,
        )
        reconstruction = self._reconstruct(observation) if evicted else preliminary
        self._last_reconstruction = reconstruction
        self._last_key = key
        return reconstruction

    def select_actor_input(
        self, payload: dict[str, Any], deterministic: bool = True
    ) -> dict[str, Any] | None:
        reconstruction = self.observe_actor_input(payload)
        actor_input = self._last_actor_input
        if actor_input is None:
            raise ContractError("actor input was not retained")
        candidates = enumerate_ego_candidates(actor_input["legalActions"])
        if not candidates:
            return None
        features = torch.tensor(reconstruction.features.values, dtype=torch.float32)
        scores = torch.tensor(
            [
                actor_input["table"]["scores"]["own"] / 5.0,
                actor_input["table"]["scores"]["opponent"] / 5.0,
            ],
            dtype=torch.float32,
        )
        candidate_repr = torch.stack(
            [encode_candidate(candidate, features, scores) for candidate in candidates]
        ).unsqueeze(0)
        mask = torch.ones(1, len(candidates), dtype=torch.bool)
        phase = torch.zeros(1, len(PHASES), dtype=torch.float32)
        phase[0, PHASE_INDEX[actor_input["table"]["phase"]["kind"]]] = 1.0
        ownership = torch.tensor(reconstruction.beliefs.ownership, dtype=torch.float32).unsqueeze(0)
        set_beliefs = torch.tensor(
            reconstruction.beliefs.set_beliefs, dtype=torch.float32
        ).unsqueeze(0)
        difficulty = torch.tensor([[self.difficulty.normalized]], dtype=torch.float32)
        with torch.no_grad():
            logits = self.actor(
                reconstruction.observation_repr,
                reconstruction.card_repr,
                *(
                    value.to(self.device)
                    for value in (
                        ownership,
                        set_beliefs,
                        features.unsqueeze(0),
                        phase,
                        scores.unsqueeze(0),
                        difficulty,
                        candidate_repr,
                        mask,
                    )
                ),
            ).cpu()
        probabilities = masked_action_distribution(logits, mask)
        index = int(select_action(probabilities, mask, deterministic).item())
        chosen = candidates[index]
        return {
            "action": chosen.payload,
            "candidateIndex": index,
            "candidates": [candidate.payload for candidate in candidates],
            "probabilities": probabilities.detach().cpu().numpy()[0].tolist(),
        }

    def select_action(
        self,
        payload: dict[str, Any] | AuthorizedObservation,
        deterministic: bool = True,
        now_ms: int = 0,
    ) -> dict[str, Any] | None:
        observation = (
            payload
            if isinstance(payload, AuthorizedObservation)
            else parse_observation(payload, now_ms=now_ms)
        )
        reconstruction = self.observe(observation, now_ms=now_ms)
        if not observation.eligible_to_act():
            return None
        candidates = enumerate_legal_candidates(observation)
        if not candidates:
            return None
        logits, mask = self._score_candidates(observation, reconstruction, candidates)
        probabilities = masked_action_distribution(logits, mask)
        index = int(select_action(probabilities, mask, deterministic).item())
        chosen = candidates[index]
        return {
            "action": chosen.payload,
            "candidateIndex": index,
            "candidates": [candidate.payload for candidate in candidates],
            "probabilities": probabilities.detach().cpu().numpy()[0].tolist(),
        }

    def critic_value(self, critic_input: CriticInput) -> float:
        vector = encode_critic_input(critic_input).unsqueeze(0).to(self.device)
        with torch.no_grad():
            value = self.critic(vector)
        return float(value.item())

    def save(self, path: str | Path) -> None:
        save_checkpoint(path, self.transformer, self.actor, self.critic, self.config)

    def load(self, path: str | Path) -> None:
        transformer, actor, critic, config = load_checkpoint(path)
        self.transformer = transformer
        self.actor = actor
        self.critic = critic
        self.config = config

    def _reconstruct(self, observation: AuthorizedObservation) -> Reconstruction:
        constraints = deduce_constraints(
            observation,
            self.memory.events,
            self.memory.forgotten_request,
        )
        events = list(self.memory.events)
        encoded = self._encode(
            encode_observation_vector(observation, self.difficulty.normalized), events
        )
        logits = encoded["ownership_logits"][0].cpu().numpy()
        beliefs = reconstruct_beliefs(
            observation,
            constraints,
            logits=logits,
            sample_seed=self.seed,
        )
        features = extract_strategic_features(
            observation,
            beliefs,
            events,
            current_index=self.memory.next_index,
            history_complete=not self.memory.forgotten_request,
        )
        return Reconstruction(
            beliefs=beliefs,
            features=features,
            observation_repr=encoded["observation"],
            card_repr=encoded["card_representations"],
            logits=encoded["ownership_logits"],
            diagnostics=diagnostic_matrices(features),
        )

    def _score_candidates(
        self,
        observation: AuthorizedObservation,
        reconstruction: Reconstruction,
        candidates: list[ActionCandidate],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = torch.tensor(reconstruction.features.values, dtype=torch.float32)
        scores = torch.tensor(
            [observation.scores["A"] / 5.0, observation.scores["B"] / 5.0],
            dtype=torch.float32,
        )
        candidate_repr = torch.stack(
            [encode_candidate(candidate, features, scores) for candidate in candidates]
        ).unsqueeze(0)
        mask = torch.ones(1, len(candidates), dtype=torch.bool)
        phase = torch.zeros(1, len(PHASES), dtype=torch.float32)
        phase[0, PHASE_INDEX[observation.phase_kind]] = 1.0
        ownership = torch.tensor(reconstruction.beliefs.ownership, dtype=torch.float32).unsqueeze(0)
        set_beliefs = torch.tensor(
            reconstruction.beliefs.set_beliefs, dtype=torch.float32
        ).unsqueeze(0)
        difficulty = torch.tensor([[self.difficulty.normalized]], dtype=torch.float32)
        with torch.no_grad():
            logits = self.actor(
                reconstruction.observation_repr,
                reconstruction.card_repr,
                *(
                    value.to(self.device)
                    for value in (
                        ownership,
                        set_beliefs,
                        features.unsqueeze(0),
                        phase,
                        scores.unsqueeze(0),
                        difficulty,
                        candidate_repr,
                        mask,
                    )
                ),
            ).cpu()
        return logits, mask
