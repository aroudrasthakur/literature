"""Training views as compact arrays.

A parsed view keeps its JSON and takes about 100 KB. Training needs only the
arrays below, a few KB per record, so a shuffle buffer can hold thousands.
Labels stay in their own fields and never enter the actor's arrays.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from literature_ai.contracts.actions import ActionCandidate
from literature_ai.contracts.catalog import CARD_COUNT, card_index, is_card_id, is_set_id
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.outputs import FEATURE_COUNT
from literature_ai.contracts.seats import PLAYER_COUNT
from literature_ai.data.training_view import (
    TrainingViewExample,
    context_code,
    eligible_owners,
    enumerate_ego_candidates,
    merged_actor_history,
    selected_candidate_index,
)
from literature_ai.models.actor import candidate_values
from literature_ai.models.embeddings import (
    EVENT_COLUMNS,
    EVENT_EXTRAS,
    EVENT_TYPE_INDEX,
    PHASE_INDEX,
    encode_actor_input_vector,
    encode_events,
    event_batch_from,
    pad_events,
)
from literature_ai.reasoning.constraints import POSSIBLE


@dataclass(slots=True)
class EncodedDemonstration:
    """The legal actions of a decision, in order, and the one that was chosen."""

    candidates: np.ndarray
    kinds: tuple[str, ...]
    selected: int
    phase: int
    scores: tuple[float, float]


@dataclass(slots=True)
class EncodedView:
    game_id: str
    split: str
    difficulty: int
    observation: np.ndarray
    events: np.ndarray
    extras: np.ndarray
    owners: np.ndarray
    unknown_mask: np.ndarray
    eligible: np.ndarray
    demonstration: EncodedDemonstration | None = None

    @property
    def history_length(self) -> int:
        return len(self.events)


def encode_payload(payload: dict[str, Any], demonstration: bool = False) -> EncodedView:
    """Encode a record that `parse_training_view` has already accepted."""
    actor_input, targets = payload["input"], payload["targets"]
    return _encode(
        payload["gameId"],
        payload["split"],
        actor_input,
        merged_actor_history(actor_input),
        np.asarray([-1 if owner is None else owner for owner in targets["owners"]], dtype=np.int8),
        np.asarray(targets["unknownMask"], dtype=bool),
        encode_demonstration(actor_input, targets) if demonstration else None,
    )


def encode_view(view: TrainingViewExample, demonstration: bool = False) -> EncodedView:
    return _encode(
        view.game_id,
        view.split,
        view.input,
        view.history,
        view.owners.astype(np.int8),
        view.unknown_mask,
        encode_demonstration(view.input, view.targets) if demonstration else None,
    )


def _encode(
    game_id: str,
    split: str,
    actor_input: dict[str, Any],
    history: list[Any],
    owners: np.ndarray,
    unknown_mask: np.ndarray,
    demonstration: EncodedDemonstration | None,
) -> EncodedView:
    arrays = encode_events(history)
    return _encoded(game_id, split, actor_input, arrays, owners, unknown_mask, demonstration)


def _encoded(
    game_id: str,
    split: str,
    actor_input: dict[str, Any],
    history: tuple[np.ndarray, np.ndarray],
    owners: np.ndarray,
    unknown_mask: np.ndarray,
    demonstration: EncodedDemonstration | None,
) -> EncodedView:
    difficulty = int(actor_input["difficulty"])
    events, extras = history
    return EncodedView(
        game_id=game_id,
        split=split,
        difficulty=difficulty,
        observation=encode_actor_input_vector(actor_input, difficulty / 100.0),
        events=events,
        extras=extras,
        owners=owners,
        unknown_mask=unknown_mask,
        eligible=eligible_owners(actor_input),
        demonstration=demonstration,
    )


def encode_decision_view(
    actor_input: dict[str, Any],
    candidates: list[ActionCandidate],
    owners: np.ndarray,
    unknown_mask: np.ndarray,
) -> EncodedView:
    """Encode an accepted actor input and its legal actions. Nothing is selected yet."""
    decision = _encode_candidates(actor_input, candidates, 0)
    arrays = encode_actor_history(actor_input)
    return _encoded("", "", actor_input, arrays, owners, unknown_mask, decision)


_OUTCOMES = {"failure": 1, "success": 2}


def encode_actor_history(actor_input: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """`encode_events(merged_actor_history(...))` in one pass, for live games.

    A game encodes its whole history again at every decision, and building an object
    for each event took most of that time. The tests compare both on real games.
    """

    def seat(value: object) -> int:
        return value + 1 if isinstance(value, int) and 0 <= value < PLAYER_COUNT else 0

    tagged = [(-int(entry["eventsAgo"]), 0, entry) for entry in actor_input["history"]]
    tagged += [(-int(entry["eventsAgo"]), 1, entry) for entry in actor_input["privateHistory"]]
    tagged.sort(key=lambda item: item[:2])
    columns: list[int] = []
    extras: list[float] = []
    for ago, _private, entry in tagged:
        event = entry["event"]
        get = event.get
        card, set_id = get("cardId"), get("setId")
        changes, context = entry.get("cardCountChanges"), entry.get("context")
        requests_ago = entry.get("requestsAgo")
        columns += (
            EVENT_TYPE_INDEX[event["kind"]],
            card_index(card) + 1 if is_card_id(card) else 0,
            seat(get("requester")),
            seat(get("target", get("candidate", get("teammate")))),
            seat(get("seat", get("declarer", get("activeSeat")))),
            set_id if is_set_id(set_id) else 0,
            _OUTCOMES.get(get("outcome"), 0),
            -ago,
        )
        extras += (
            min(1.0, entry.get("msAgo", 0) / 60_000.0),
            min(1.0, entry["missingLater"] / 32.0),
            0.0 if requests_ago is None else min(1.0, requests_ago / 32.0),
            0.0 if requests_ago is None else 1.0,
            sum(map(abs, changes)) / 12.0 if changes else 0.0,
            context_code(context) if context else 0.0,
        )
    return (
        np.array(columns, dtype=np.int32).reshape(-1, len(EVENT_COLUMNS)),
        np.array(extras, dtype=np.float32).reshape(-1, EVENT_EXTRAS),
    )


def encode_demonstration(
    actor_input: dict[str, Any], targets: dict[str, Any]
) -> EncodedDemonstration:
    candidates = enumerate_ego_candidates(actor_input["legalActions"])
    selected = selected_candidate_index(candidates, targets.get("action"))
    return _encode_candidates(actor_input, candidates, selected)


def _encode_candidates(
    actor_input: dict[str, Any], candidates: list[ActionCandidate], selected: int
) -> EncodedDemonstration:
    scores = actor_input["table"]["scores"]
    pair = (scores["own"] / 5.0, scores["opponent"] / 5.0)
    # Training views carry no strategic features, so the actor sees zeros.
    shared = [0.0] * FEATURE_COUNT + list(pair)
    return EncodedDemonstration(
        candidates=np.array(
            [candidate_values(candidate) + shared for candidate in candidates], dtype=np.float32
        ),
        kinds=tuple(candidate.kind for candidate in candidates),
        selected=selected,
        phase=PHASE_INDEX[actor_input["table"]["phase"]["kind"]],
        scores=pair,
    )


def collate_demonstrations(
    views: list[EncodedView], device: torch.device, pin_memory: bool = True, history: bool = True
) -> dict[str, Any]:
    """The actor's inputs for a batch of decisions. Owner labels are left out.

    Without `history` it leaves out what only the Transformer reads.
    """
    decisions = [view.demonstration for view in views if view.demonstration is not None]
    if len(decisions) != len(views):
        raise ContractError("imitation requires records that were encoded with their actions")
    size = len(views)
    widest = max(len(decision.kinds) for decision in decisions)
    candidates = np.zeros((size, widest, decisions[0].candidates.shape[-1]), dtype=np.float32)
    mask = np.zeros((size, widest), dtype=bool)
    phase = np.zeros((size, len(PHASE_INDEX)), dtype=np.float32)
    for row, decision in enumerate(decisions):
        count = len(decision.kinds)
        if not 0 <= decision.selected < count:
            raise ContractError("selected demonstration action is out of range")
        candidates[row, :count] = decision.candidates
        mask[row, :count] = True
        phase[row, decision.phase] = 1.0
    host = {
        "candidates": torch.from_numpy(candidates),
        "candidate_mask": torch.from_numpy(mask),
        "phase": torch.from_numpy(phase),
        "scores": torch.tensor([decision.scores for decision in decisions], dtype=torch.float32),
        "difficulty": torch.tensor(
            [[view.difficulty / 100.0] for view in views], dtype=torch.float32
        ),
        "selected": torch.tensor([decision.selected for decision in decisions]),
        "eligible_owners": torch.from_numpy(np.stack([view.eligible for view in views])),
    }
    if history:
        host["observation_vectors"] = torch.from_numpy(np.stack([v.observation for v in views]))
        host.update(pad_events([(view.events, view.extras) for view in views]))
    if pin_memory and device.type == "cuda":
        host = {name: value.pin_memory() for name, value in host.items()}
    batch = {name: value.to(device, non_blocking=True) for name, value in host.items()}
    if history:
        events = {name: batch.pop(name) for name in ("columns", "extras", "padding")}
        batch["event_batch"] = event_batch_from(events)
    return {
        **batch,
        "lengths": [view.history_length for view in views],
        "kinds": [decision.kinds[decision.selected] for decision in decisions],
    }


def collate_views(
    views: list[EncodedView], device: torch.device, pin_memory: bool = True
) -> dict[str, Any]:
    """One padded batch. From pinned memory, a GPU copies it in the background."""
    host = {
        "observation_vectors": torch.from_numpy(np.stack([view.observation for view in views])),
        "true_owners": torch.from_numpy(np.stack([view.owners for view in views])),
        "unknown_owner_mask": torch.from_numpy(np.stack([view.unknown_mask for view in views])),
        "eligible_owners": torch.from_numpy(np.stack([view.eligible for view in views])),
        **pad_events([(view.events, view.extras) for view in views]),
    }
    if pin_memory and device.type == "cuda":
        host = {name: value.pin_memory() for name, value in host.items()}
    batch = {name: value.to(device, non_blocking=True) for name, value in host.items()}
    owners = batch["true_owners"].long()
    events = {name: batch.pop(name) for name in ("columns", "extras", "padding")}
    return {
        **batch,
        "true_owners": owners,
        "unresolved_mask": owners >= 0,
        # Views carry no deductions, so every owner stays possible for the loss.
        "constraints": torch.full(
            (len(views), CARD_COUNT, PLAYER_COUNT), POSSIBLE, dtype=torch.int8, device=device
        ),
        "event_batch": event_batch_from(events),
        "padding_mask": events["padding"],
    }
