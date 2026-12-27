from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from literature_ai.contracts.actions import ActionCandidate
from literature_ai.contracts.catalog import CARD_COUNT
from literature_ai.contracts.critic import CriticInput
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.events import ObservedEvent
from literature_ai.contracts.observation import PHASES, AuthorizedObservation
from literature_ai.contracts.seats import PLAYER_COUNT
from literature_ai.models.actor import ActorNetwork, encode_candidate
from literature_ai.models.config import ModelConfig
from literature_ai.models.critic import CriticNetwork, encode_critic_input
from literature_ai.models.embeddings import (
    PHASE_INDEX,
    batch_event_tensors,
    encode_observation_vector,
)
from literature_ai.models.transformer import OwnershipTransformer
from literature_ai.reasoning.constraints import CONFIRMED, IMPOSSIBLE, ConstraintState


@dataclass
class TrainingBatchInputs:
    observation_vectors: torch.Tensor
    event_batch: dict[str, torch.Tensor]
    difficulty: torch.Tensor


class TrainablePolicy(nn.Module):
    """Gradient-enabled training interface over the existing networks."""

    def __init__(
        self,
        transformer: OwnershipTransformer,
        actor: ActorNetwork,
        critic: CriticNetwork,
        config: ModelConfig | None = None,
    ) -> None:
        super().__init__()
        self.transformer = transformer
        self.actor = actor
        self.critic = critic
        self.config = config or transformer.config

    def set_train_mode(self, freeze_belief_encoder: bool) -> None:
        self.actor.train()
        self.critic.train()
        if freeze_belief_encoder:
            self.transformer.eval()
            for parameter in self.transformer.parameters():
                parameter.requires_grad = False
        else:
            self.transformer.train()
            for parameter in self.transformer.parameters():
                parameter.requires_grad = True

    def set_eval_mode(self) -> None:
        self.transformer.eval()
        self.actor.eval()
        self.critic.eval()

    def encode_observations(
        self,
        observations: list[AuthorizedObservation],
        histories: list[list[ObservedEvent]],
        difficulties: list[float],
        device: torch.device,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
        vectors = torch.tensor(
            np.stack(
                [
                    encode_observation_vector(observation, difficulty)
                    for observation, difficulty in zip(observations, difficulties, strict=True)
                ]
            ),
            dtype=torch.float32,
            device=device,
        )
        event_batch = batch_event_tensors(histories, [len(history) for history in histories])
        event_batch = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in event_batch.items()
        }
        difficulty = torch.tensor(difficulties, dtype=torch.float32, device=device).unsqueeze(-1)
        return vectors, event_batch, difficulty

    def ownership_logits(
        self,
        observations: list[AuthorizedObservation],
        histories: list[list[ObservedEvent]],
        difficulties: list[float],
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        vectors, event_batch, _difficulty = self.encode_observations(
            observations, histories, difficulties, device
        )
        return self.transformer(vectors, event_batch)

    def constrained_log_probs(
        self,
        logits: torch.Tensor,
        constraints: list[ConstraintState] | torch.Tensor,
        resolved_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if logits.ndim != 3 or logits.shape[-2:] != (CARD_COUNT, PLAYER_COUNT):
            raise ContractError("ownership logits must have shape [B, 54, 6]")
        masked = logits.clone()
        if isinstance(constraints, torch.Tensor):
            if resolved_mask is None:
                raise ContractError("resolved_mask is required with tensor constraints")
            impossible = constraints == IMPOSSIBLE
            confirmed = constraints == CONFIRMED
            masked = masked.masked_fill(impossible, -1e9)
            confirmed_rows = confirmed.any(dim=-1)
            confirmed_owner = confirmed.float().argmax(dim=-1)
            forced = torch.full_like(masked, -1e9)
            forced.scatter_(-1, confirmed_owner.unsqueeze(-1), 0.0)
            masked = torch.where(confirmed_rows.unsqueeze(-1), forced, masked)
            masked = torch.where(resolved_mask.unsqueeze(-1), torch.zeros_like(masked), masked)
            return torch.log_softmax(masked, dim=-1)
        for index, constraint in enumerate(constraints):
            matrix = torch.tensor(constraint.matrix, dtype=torch.int8, device=logits.device)
            resolved = torch.tensor(
                constraint.resolved_mask, dtype=torch.bool, device=logits.device
            )
            row = masked[index]
            row = row.masked_fill(matrix == IMPOSSIBLE, -1e9)
            confirmed = matrix == CONFIRMED
            confirmed_rows = confirmed.any(dim=-1)
            confirmed_owner = confirmed.float().argmax(dim=-1)
            forced = torch.full_like(row, -1e9)
            forced.scatter_(-1, confirmed_owner.unsqueeze(-1), 0.0)
            row = torch.where(confirmed_rows.unsqueeze(-1), forced, row)
            masked[index] = torch.where(resolved.unsqueeze(-1), torch.zeros_like(row), row)
        return torch.log_softmax(masked, dim=-1)

    def score_candidates(
        self,
        observation: AuthorizedObservation,
        reconstruction_observation: torch.Tensor,
        card_repr: torch.Tensor,
        ownership: torch.Tensor,
        set_beliefs: torch.Tensor,
        features: torch.Tensor,
        difficulty: float,
        candidates: list[ActionCandidate],
        device: torch.device,
        candidate_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits, mask = self.score_candidates_batch(
            [observation],
            reconstruction_observation
            if reconstruction_observation.ndim == 2
            else reconstruction_observation.unsqueeze(0),
            card_repr if card_repr.ndim == 3 else card_repr.unsqueeze(0),
            ownership if ownership.ndim == 3 else ownership.unsqueeze(0),
            set_beliefs if set_beliefs.ndim == 3 else set_beliefs.unsqueeze(0),
            features if features.ndim == 4 else features.unsqueeze(0),
            [difficulty],
            [candidates],
            device,
            None if candidate_mask is None else candidate_mask.unsqueeze(0),
        )
        return logits, mask

    def score_candidates_batch(
        self,
        observations: list[AuthorizedObservation],
        observation_repr: torch.Tensor,
        card_repr: torch.Tensor,
        ownership: torch.Tensor,
        set_beliefs: torch.Tensor,
        features: torch.Tensor,
        difficulties: list[float],
        candidate_lists: list[list[ActionCandidate]],
        device: torch.device,
        candidate_masks: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not candidate_lists or any(not candidates for candidates in candidate_lists):
            raise ContractError("cannot score an empty candidate list")
        batch = len(observations)
        max_candidates = max(len(candidates) for candidates in candidate_lists)
        candidate_dim = encode_candidate(
            candidate_lists[0][0],
            features[0],
            torch.tensor(
                [observations[0].scores["A"] / 5.0, observations[0].scores["B"] / 5.0],
                dtype=torch.float32,
                device=features.device,
            ),
        ).shape[-1]
        candidate_repr = torch.zeros(
            batch, max_candidates, candidate_dim, dtype=torch.float32, device=device
        )
        mask = torch.zeros(batch, max_candidates, dtype=torch.bool, device=device)
        phase = torch.zeros(batch, len(PHASES), dtype=torch.float32, device=device)
        scores = torch.zeros(batch, 2, dtype=torch.float32, device=device)
        for row, (observation, candidates) in enumerate(
            zip(observations, candidate_lists, strict=True)
        ):
            scores[row] = torch.tensor(
                [observation.scores["A"] / 5.0, observation.scores["B"] / 5.0],
                dtype=torch.float32,
                device=device,
            )
            phase[row, PHASE_INDEX[observation.phase_kind]] = 1.0
            for column, candidate in enumerate(candidates):
                candidate_repr[row, column] = encode_candidate(
                    candidate, features[row].detach().cpu(), scores[row].detach().cpu()
                ).to(device)
                mask[row, column] = True
        if candidate_masks is not None:
            if candidate_masks.shape != mask.shape:
                raise ContractError("candidate mask shape does not match padded candidates")
            mask = mask & candidate_masks.to(device)
        logits = self.actor(
            observation_repr.to(device),
            card_repr.to(device),
            ownership.to(device),
            set_beliefs.to(device),
            features.to(device),
            phase,
            scores,
            torch.tensor(difficulties, dtype=torch.float32, device=device).unsqueeze(-1),
            candidate_repr,
            mask,
        )
        return logits, mask

    def action_log_probs(self, logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if mask.sum(dim=-1).eq(0).any():
            raise ContractError("cannot compute log probabilities for an empty candidate set")
        masked = logits.masked_fill(~mask, -1e9)
        return torch.log_softmax(masked, dim=-1)

    def entropy(self, logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        log_probs = self.action_log_probs(logits, mask)
        probs = log_probs.exp() * mask.float()
        return -(probs * log_probs).sum(dim=-1)

    def value(self, critic_input: CriticInput, device: torch.device) -> torch.Tensor:
        vector = encode_critic_input(critic_input).to(device).unsqueeze(0)
        return self.critic(vector)

    def value_batch(self, critic_inputs: list[CriticInput], device: torch.device) -> torch.Tensor:
        vectors = torch.stack([encode_critic_input(item).to(device) for item in critic_inputs])
        return self.critic(vectors)
