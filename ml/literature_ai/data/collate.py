from __future__ import annotations

import numpy as np
import torch

from literature_ai.contracts.actions import ActionCandidate
from literature_ai.contracts.catalog import CARD_COUNT
from literature_ai.contracts.observation import parse_observation
from literature_ai.contracts.seats import PLAYER_COUNT
from literature_ai.data.schema import ImitationExample, SupervisedExample
from literature_ai.data.training_view import TrainingViewExample, eligible_owners
from literature_ai.models.actor import encode_candidate
from literature_ai.models.embeddings import (
    batch_event_tensors,
    encode_actor_input_vector,
    encode_observation_vector,
)
from literature_ai.reasoning.constraints import IMPOSSIBLE, POSSIBLE


def collate_supervised(
    examples: list[SupervisedExample] | list[TrainingViewExample],
    device: torch.device,
) -> dict[str, torch.Tensor | list]:
    if examples and isinstance(examples[0], TrainingViewExample):
        views = [example for example in examples if isinstance(example, TrainingViewExample)]
        if len(views) != len(examples):
            raise TypeError("supervised batches cannot mix training views and schema version 1")
        vectors = np.stack(
            [
                encode_actor_input_vector(example.input, example.difficulty / 100.0)
                for example in views
            ]
        )
        histories = [example.history for example in views]
        event_batch = batch_event_tensors(histories, [len(history) for history in histories])
        open_constraints = np.full((CARD_COUNT, PLAYER_COUNT), POSSIBLE, dtype=np.int8)
        return {
            "observation_vectors": torch.tensor(vectors, dtype=torch.float32, device=device),
            "event_batch": {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in event_batch.items()
            },
            "padding_mask": event_batch["padding"].to(device),
            "true_owners": torch.tensor(
                np.stack([example.owners for example in views]),
                dtype=torch.long,
                device=device,
            ),
            "unresolved_mask": torch.tensor(
                np.stack([example.unresolved_mask for example in views]),
                dtype=torch.bool,
                device=device,
            ),
            "unknown_owner_mask": torch.tensor(
                np.stack([example.unknown_mask for example in views]),
                dtype=torch.bool,
                device=device,
            ),
            "constraints": torch.tensor(
                np.stack([open_constraints for _ in views]),
                dtype=torch.int8,
                device=device,
            ),
            "eligible_owners": torch.tensor(
                np.stack([eligible_owners(example.input) for example in views]),
                dtype=torch.bool,
                device=device,
            ),
            "examples": views,
        }
    observations = [parse_observation(example.observation) for example in examples]
    vectors = np.stack(
        [
            encode_observation_vector(observation, example.difficulty / 100.0)
            for observation, example in zip(observations, examples, strict=True)
        ]
    )
    histories = [example.history for example in examples]
    event_batch = batch_event_tensors(histories, [len(history) for history in histories])
    return {
        "observation_vectors": torch.tensor(vectors, dtype=torch.float32, device=device),
        "event_batch": {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in event_batch.items()
        },
        "padding_mask": event_batch["padding"].to(device),
        "true_owners": torch.tensor(
            np.stack([example.true_owners for example in examples]),
            dtype=torch.long,
            device=device,
        ),
        "unresolved_mask": torch.tensor(
            np.stack([example.unresolved_mask for example in examples]),
            dtype=torch.bool,
            device=device,
        ),
        "unknown_owner_mask": torch.tensor(
            np.stack([example.unknown_owner_mask for example in examples]),
            dtype=torch.bool,
            device=device,
        ),
        "constraints": torch.tensor(
            np.stack([example.constraints for example in examples]),
            dtype=torch.int8,
            device=device,
        ),
        "eligible_owners": torch.tensor(
            np.stack([example.constraints != IMPOSSIBLE for example in examples]),
            dtype=torch.bool,
            device=device,
        ),
        "examples": examples,
    }


def collate_candidates(
    candidate_lists: list[list[ActionCandidate]],
    features: list[torch.Tensor],
    scores: list[torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_candidates = max(len(candidates) for candidates in candidate_lists)
    encoded_rows = []
    masks = []
    for candidates, feature, score in zip(candidate_lists, features, scores, strict=True):
        encoded = [encode_candidate(candidate, feature, score) for candidate in candidates]
        width = encoded[0].shape[-1]
        padded = torch.zeros(max_candidates, width, dtype=torch.float32)
        mask = torch.zeros(max_candidates, dtype=torch.bool)
        for index, row in enumerate(encoded):
            padded[index] = row
            mask[index] = True
        encoded_rows.append(padded)
        masks.append(mask)
    return (
        torch.stack(encoded_rows).to(device),
        torch.stack(masks).to(device),
    )


def collate_imitation(
    examples: list[ImitationExample],
    device: torch.device,
) -> dict[str, torch.Tensor | list]:
    observations = [parse_observation(example.observation) for example in examples]
    vectors = np.stack(
        [
            encode_observation_vector(observation, example.difficulty / 100.0)
            for observation, example in zip(observations, examples, strict=True)
        ]
    )
    histories = [example.history for example in examples]
    event_batch = batch_event_tensors(histories, [len(history) for history in histories])
    max_candidates = max(len(example.candidates) for example in examples)
    mask = torch.zeros(len(examples), max_candidates, dtype=torch.bool, device=device)
    selected = torch.tensor(
        [example.selected_index for example in examples], dtype=torch.long, device=device
    )
    for row, example in enumerate(examples):
        mask[row, : len(example.candidates)] = True
    return {
        "observation_vectors": torch.tensor(vectors, dtype=torch.float32, device=device),
        "event_batch": {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in event_batch.items()
        },
        "candidate_mask": mask,
        "selected_index": selected,
        "examples": examples,
    }
