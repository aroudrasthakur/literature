from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from literature_ai.contracts.catalog import (
    CARD_COUNT,
    CARD_IDS,
    SET_COUNT,
    card_index,
    cards_in_set,
    set_id_of,
)
from literature_ai.contracts.events import EVENT_TYPES, ActorHistoryEvent, ObservedEvent
from literature_ai.contracts.observation import PHASES, AuthorizedObservation
from literature_ai.contracts.seats import PLAYER_COUNT, SEAT_IDS, seat_index
from literature_ai.models.config import ModelConfig

EVENT_TYPE_INDEX = {name: index for index, name in enumerate(EVENT_TYPES)}
PHASE_INDEX = {name: index for index, name in enumerate(PHASES)}
OBSERVATION_DIM = (
    CARD_COUNT + CARD_COUNT + PLAYER_COUNT + 2 + len(PHASES) + PLAYER_COUNT + 4 + 2 + 2
)


class SinusoidalPosition(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        device = positions.device
        half = self.dim // 2
        freq = torch.exp(
            torch.arange(half, device=device, dtype=torch.float32)
            * (-math.log(10000.0) / max(half - 1, 1))
        )
        angles = positions.to(torch.float32).unsqueeze(-1) * freq
        encoding = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        if encoding.shape[-1] < self.dim:
            encoding = torch.nn.functional.pad(encoding, (0, self.dim - encoding.shape[-1]))
        return encoding[..., : self.dim]


def encode_observation_vector(observation: AuthorizedObservation, difficulty: float) -> np.ndarray:
    own = np.array(observation.own_hand_mask(), dtype=np.float32)
    resolved = np.array(observation.resolved_mask(), dtype=np.float32)
    counts = np.array(observation.card_counts(), dtype=np.float32) / 54.0
    scores = np.array([observation.scores["A"], observation.scores["B"]], dtype=np.float32) / 5.0
    phase = np.zeros(len(PHASES), dtype=np.float32)
    phase[PHASE_INDEX[observation.phase_kind]] = 1.0
    actor = np.zeros(PLAYER_COUNT, dtype=np.float32)
    actor_id = (
        observation.phase.get("activePlayerId")
        or observation.phase.get("declarerId")
        or observation.phase.get("outgoingPlayerId")
    )
    if isinstance(actor_id, str) and actor_id in SEAT_IDS:
        actor[seat_index(actor_id)] = 1.0
    request = np.zeros(4, dtype=np.float32)
    if observation.latest_request is not None:
        request[0] = seat_index(observation.latest_request.requester_id) / 5.0
        request[1] = seat_index(observation.latest_request.target_id) / 5.0
        request[2] = card_index(observation.latest_request.card_id) / 53.0
        request[3] = 1.0 if observation.latest_request.outcome == "success" else 0.0
    vector = np.concatenate(
        [
            own,
            resolved,
            counts,
            scores,
            phase,
            actor,
            request,
            np.array(
                [difficulty, min(1.0, observation.remaining_ms / 60_000.0)],
                dtype=np.float32,
            ),
            np.array([0.0, 0.0], dtype=np.float32),
        ]
    )
    if vector.shape != (OBSERVATION_DIM,):
        raise ValueError(
            f"observation vector has shape {vector.shape}, expected {(OBSERVATION_DIM,)}"
        )
    return vector


def _seat_feature(value: str | int | None) -> float:
    if value is None:
        return 0.0
    if isinstance(value, int):
        return value / 5.0
    return seat_index(value) / 5.0


def _seat_embedding_index(value: str | int | None) -> int:
    if value is None:
        return 0
    if isinstance(value, int):
        return value + 1
    return seat_index(value) + 1


def _pacing_features(pacing: object) -> np.ndarray:
    if isinstance(pacing, dict) and pacing.get("known") is True:
        events = pacing.get("events", 0)
        count = float(events) if isinstance(events, int) else 0.0
        return np.array([1.0, min(1.0, count / 128.0)], dtype=np.float32)
    return np.array([0.0, 0.0], dtype=np.float32)


def encode_actor_input_vector(actor_input: dict, difficulty: float) -> np.ndarray:
    own = np.zeros(CARD_COUNT, dtype=np.float32)
    for card_id in actor_input["ownHand"]:
        own[card_index(card_id)] = 1.0
    resolved = np.zeros(CARD_COUNT, dtype=np.float32)
    for awarded in actor_input["table"]["awardedSets"]:
        for card_id in cards_in_set(int(awarded["setId"])):
            resolved[card_index(card_id)] = 1.0
    counts = np.array(actor_input["table"]["cardCounts"], dtype=np.float32) / 54.0
    scores = (
        np.array(
            [
                actor_input["table"]["scores"]["own"],
                actor_input["table"]["scores"]["opponent"],
            ],
            dtype=np.float32,
        )
        / 5.0
    )
    phase = np.zeros(len(PHASES), dtype=np.float32)
    phase_kind = actor_input["table"]["phase"]["kind"]
    phase[PHASE_INDEX[phase_kind]] = 1.0
    actor = np.zeros(PLAYER_COUNT, dtype=np.float32)
    phase_payload = actor_input["table"]["phase"]
    actor_id = (
        phase_payload.get("activeSeat")
        if "activeSeat" in phase_payload
        else phase_payload.get("declarer", phase_payload.get("outgoingSeat"))
    )
    if isinstance(actor_id, int) and 0 <= actor_id < PLAYER_COUNT:
        actor[actor_id] = 1.0
    request = np.zeros(4, dtype=np.float32)
    latest = actor_input["table"]["latestRequest"]
    if latest is not None:
        request[0] = _seat_feature(latest.get("requester"))
        request[1] = _seat_feature(latest.get("target"))
        request[2] = card_index(latest["cardId"]) / 53.0
        request[3] = 1.0 if latest.get("outcome") == "success" else 0.0
    vector = np.concatenate(
        [
            own,
            resolved,
            counts,
            scores,
            phase,
            actor,
            request,
            np.array(
                [difficulty, min(1.0, actor_input["remainingMs"] / 60_000.0)],
                dtype=np.float32,
            ),
            _pacing_features(actor_input.get("pacing")),
        ]
    )
    if vector.shape != (OBSERVATION_DIM,):
        raise ValueError(
            f"observation vector has shape {vector.shape}, expected {(OBSERVATION_DIM,)}"
        )
    return vector


def encode_event_features(
    event: ObservedEvent | ActorHistoryEvent, current_index: int
) -> np.ndarray:
    features = np.zeros(16, dtype=np.float32)
    features[0] = EVENT_TYPE_INDEX[event.event_type] / max(len(EVENT_TYPES) - 1, 1)
    features[1] = 0.0 if event.card_id is None else card_index(event.card_id) / 53.0
    features[2] = 0.0 if event.set_id is None else (event.set_id - 1) / 8.0
    features[3] = _seat_feature(event.requester_id)
    features[4] = _seat_feature(event.target_id)
    features[5] = _seat_feature(event.actor_id)
    features[6] = 0.0 if event.request_succeeded is None else float(event.request_succeeded)
    features[7] = min(1.0, max(0, current_index - event.observation_index) / 32.0)
    features[8] = event.observation_index / 64.0
    return features


class EventEmbedding(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.event_type = nn.Embedding(len(EVENT_TYPES), config.event_embedding_dim)
        self.card = nn.Embedding(CARD_COUNT + 1, config.card_embedding_dim)
        self.seat = nn.Embedding(PLAYER_COUNT + 1, config.seat_embedding_dim)
        self.set_embed = nn.Embedding(SET_COUNT + 1, 8)
        self.outcome = nn.Embedding(3, 4)
        self.extra = nn.Linear(6, 8)
        self.project = nn.Linear(
            config.event_embedding_dim
            + config.card_embedding_dim
            + config.seat_embedding_dim * 3
            + 8
            + 4
            + 8,
            config.event_embedding_dim,
        )
        self.to_model = nn.Linear(config.event_embedding_dim, config.model_dim)
        self.position = SinusoidalPosition(config.model_dim)

    def forward(
        self,
        event_types: torch.Tensor,
        cards: torch.Tensor,
        requesters: torch.Tensor,
        targets: torch.Tensor,
        actors: torch.Tensor,
        sets: torch.Tensor,
        outcomes: torch.Tensor,
        positions: torch.Tensor,
        extras: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pieces = [
            self.event_type(event_types),
            self.card(cards),
            self.seat(requesters),
            self.seat(targets),
            self.seat(actors),
            self.set_embed(sets),
            self.outcome(outcomes),
        ]
        if extras is None:
            extras = torch.zeros(
                *event_types.shape,
                6,
                dtype=torch.float32,
                device=event_types.device,
            )
        pieces.append(torch.relu(self.extra(extras)))
        embedded = self.to_model(torch.relu(self.project(torch.cat(pieces, dim=-1))))
        return embedded + self.position(positions)


# Columns of the integer event array, in order.
EVENT_COLUMNS = (
    "event_types",
    "cards",
    "requesters",
    "targets",
    "actors",
    "sets",
    "outcomes",
    "positions",
)
EVENT_EXTRAS = 6
_OUTCOME_INDEX = {None: 0, False: 1, True: 2}


def encode_events(
    history: list[ObservedEvent] | list[ActorHistoryEvent],
) -> tuple[np.ndarray, np.ndarray]:
    """One row per event: the columns above as int32, and the extras as float32."""
    columns = []
    extras = []
    for event in history:
        columns.append(
            (
                EVENT_TYPE_INDEX[event.event_type],
                0 if event.card_id is None else card_index(event.card_id) + 1,
                _seat_embedding_index(event.requester_id),
                _seat_embedding_index(event.target_id),
                _seat_embedding_index(event.actor_id),
                0 if event.set_id is None else event.set_id,
                _OUTCOME_INDEX[event.request_succeeded],
                event.observation_index,
            )
        )
        requests_ago = getattr(event, "requests_ago", None)
        extras.append(
            (
                min(1.0, getattr(event, "ms_ago", 0) / 60_000.0),
                min(1.0, getattr(event, "missing_later", 0) / 32.0),
                0.0 if requests_ago is None else min(1.0, requests_ago / 32.0),
                0.0 if requests_ago is None else 1.0,
                float(getattr(event, "card_count_delta", 0.0)),
                float(getattr(event, "context_code", 0.0)),
            )
        )
    return (
        np.array(columns, dtype=np.int32).reshape(-1, len(EVENT_COLUMNS)),
        np.array(extras, dtype=np.float32).reshape(-1, EVENT_EXTRAS),
    )


def pad_events(encoded: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, torch.Tensor]:
    """Pad encoded histories to the longest one. The rows after its events are padding."""
    longest = max((len(columns) for columns, _extras in encoded), default=0)
    columns = np.zeros((len(encoded), longest, len(EVENT_COLUMNS)), dtype=np.int64)
    extras = np.zeros((len(encoded), longest, EVENT_EXTRAS), dtype=np.float32)
    padding = np.ones((len(encoded), longest), dtype=bool)
    for row, (event_columns, event_extras) in enumerate(encoded):
        columns[row, : len(event_columns)] = event_columns
        extras[row, : len(event_columns)] = event_extras
        padding[row, : len(event_columns)] = False
    return {
        "columns": torch.from_numpy(columns),
        "extras": torch.from_numpy(extras),
        "padding": torch.from_numpy(padding),
    }


def event_batch_from(padded: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Name the columns for the Transformer. `max_len` stays on the CPU, where it is read."""
    columns = padded["columns"]
    return {
        **dict(zip(EVENT_COLUMNS, columns.unbind(-1), strict=True)),
        "padding": padded["padding"],
        "max_len": torch.tensor(columns.shape[1]),
        "extras": padded["extras"],
    }


def events_to(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    """Move a batch to a device, except `max_len`, which the Transformer reads on the CPU."""
    return {key: value if key == "max_len" else value.to(device) for key, value in batch.items()}


def batch_event_tensors(
    histories: list[list[ObservedEvent] | list[ActorHistoryEvent]],
    current_indices: list[int],
) -> dict[str, torch.Tensor]:
    if len(current_indices) != len(histories):
        raise ValueError("each history needs its current index")
    return event_batch_from(pad_events([encode_events(history) for history in histories]))


_ = (CARD_IDS, set_id_of)
