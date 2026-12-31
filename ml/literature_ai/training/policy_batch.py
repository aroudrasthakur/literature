"""Policy inference on decisions that are already encoded, one or many at a time.

Every row holds one seat's own observation, history, legal actions, visible
eligibility and difficulty. Rows never interact, so seats, games and difficulties
can be mixed in one batch.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from literature_ai.contracts.actions import ActionCandidate
from literature_ai.contracts.catalog import CARD_COUNT
from literature_ai.contracts.critic import CriticInput
from literature_ai.contracts.errors import ContractError
from literature_ai.data.encoding import EncodedView, collate_demonstrations, encode_decision_view
from literature_ai.models.critic import encode_critic_input
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training.imitation import encode_imitation_batch, score_encoded_batch

__all__ = ["ActorScores", "FrozenEncodings", "RolloutBatch", "encode_decision", "score_views"]

# Tokens in one Transformer pass without gradients, which bounds its memory use.
ENCODING_TOKENS = 8_192
FIXED_TOKENS = 1 + CARD_COUNT

_NO_OWNERS = np.full(CARD_COUNT, -1, dtype=np.int8)
_NOTHING_UNKNOWN = np.zeros(CARD_COUNT, dtype=bool)


@dataclass(frozen=True)
class ActorScores:
    """What the policy makes of one decision, on the CPU."""

    log_probs: torch.Tensor
    ownership: np.ndarray
    rollout_encoding: RolloutEncoding | None = None


def _tensor_state(module: torch.nn.Module) -> tuple:
    """Parameter/buffer identity, version, device and dtype of a live module."""
    return tuple(
        (id(item), item._version, item.device, item.dtype)
        for item in (*module.parameters(), *module.buffers())
    )


def _encoder_frozen(policy: TrainablePolicy) -> bool:
    encoder = policy.transformer
    return not encoder.training and not any(p.requires_grad for p in encoder.parameters())


@dataclass(frozen=True)
class FrozenRolloutGroup:
    """Exact actor inputs from one inference leaf, detached on CPU.

    Batch geometry affects roundoff: do not deduplicate rows by view content.
    The original ordered views are retained for independent failure diagnostics.
    """

    policy_id: int
    encoder_state: tuple
    actor_state: tuple
    views: tuple[EncodedView, ...]
    view_keys: tuple[bytes, ...]
    tensors: dict[str, torch.Tensor]


@dataclass(frozen=True)
class RolloutEncoding:
    group: FrozenRolloutGroup
    row: int


def encode_decision(actor_input: dict[str, Any], candidates: list[ActionCandidate]) -> EncodedView:
    """Encode a live decision. It has no owner labels, so those fields say nothing."""
    return encode_decision_view(actor_input, candidates, _NO_OWNERS, _NOTHING_UNKNOWN)


def score_views(
    policy: TrainablePolicy, views: list[EncodedView], device: torch.device,
    *, retain_encoding: bool = False,
) -> list[ActorScores]:
    """Log-probabilities of the legal actions of each decision, in their own order."""
    width = max(view.history_length for view in views) + FIXED_TOKENS
    if len(views) > 1 and len(views) * width > ENCODING_TOKENS:
        middle = len(views) // 2
        return [
            *score_views(policy, views[:middle], device, retain_encoding=retain_encoding),
            *score_views(policy, views[middle:], device, retain_encoding=retain_encoding),
        ]
    batch = collate_demonstrations(views, device, pin_memory=False)
    with torch.no_grad():
        encoded = encode_imitation_batch(policy, batch)
        logits = score_encoded_batch(policy, encoded, batch)
        log_probs = policy.action_log_probs(logits, batch["candidate_mask"]).cpu()
    ownership = encoded["ownership"].cpu().numpy()
    group = None
    if retain_encoding and _encoder_frozen(policy):
        group = FrozenRolloutGroup(
            policy_id=id(policy),
            encoder_state=_tensor_state(policy.transformer),
            actor_state=_tensor_state(policy.actor),
            views=tuple(views),
            view_keys=tuple(_rollout_view_key(view) for view in views),
            # Copy to CPU even on CPU: record.ownership must not alias this cache.
            tensors={name: value.detach().to("cpu", copy=True) for name, value in encoded.items()},
        )
    return [
        ActorScores(
            log_probs[row, : len(view.demonstration.kinds)],
            ownership[row],
            None if group is None else RolloutEncoding(group, row),
        )
        for row, view in enumerate(views)
        if view.demonstration is not None
    ]


def _view_key(view: EncodedView) -> bytes:
    """Everything that the Transformer and the projection read, and nothing else."""
    digest = hashlib.blake2b(digest_size=16)
    for array in (view.observation, view.events, view.extras, view.eligible):
        digest.update(repr(array.shape).encode())
        digest.update(array.tobytes())
    return digest.digest()


def _rollout_view_key(view: EncodedView) -> bytes:
    """Fingerprint the encoder AND actor inputs used during rollout."""
    demo = view.demonstration
    if demo is None:
        raise ContractError("rollout encoding requires legal candidates")
    digest = hashlib.blake2b(_view_key(view), digest_size=16)
    digest.update(repr((view.difficulty, demo.kinds, demo.phase, demo.scores,
                        demo.candidates.shape, demo.candidates.dtype.str)).encode())
    digest.update(demo.candidates.tobytes())
    return digest.digest()


class FrozenEncodings:
    """Transformer outputs of decisions, kept while the encoder cannot change.

    An entry is found by the content of its decision, so another observation,
    memory or difficulty is another entry. Everything is dropped when a weight of
    the encoder changes, is loaded, or moves to another device or type. While the
    encoder trains or uses dropout nothing is kept, and gradients flow as usual.
    """

    def __init__(self, policy: TrainablePolicy, device: torch.device) -> None:
        self.policy = policy
        self.device = device
        self.encoded = 0
        self._clear(None)

    def _clear(self, state: object) -> None:
        self._state = state
        self._rows: dict[bytes, int] = {}
        self._stored: dict[str, torch.Tensor] = {}

    def __len__(self) -> int:
        return len(self._rows)

    def active(self) -> bool:
        return _encoder_frozen(self.policy)

    def _encoder_state(self) -> object:
        # Every in-place change of a tensor, such as an optimizer step, raises `_version`.
        return _tensor_state(self.policy.transformer)

    def _encode(self, views: list[EncodedView]) -> dict[str, torch.Tensor]:
        self.encoded += len(views)
        batch = collate_demonstrations(views, self.device, pin_memory=False)
        return encode_imitation_batch(self.policy, batch)

    def get(self, views: list[EncodedView]) -> dict[str, torch.Tensor]:
        """What the actor needs from the encoder, one row for each view."""
        if not self.active():
            self._clear(None)
            return self._encode(views)
        state = self._encoder_state()
        if state != self._state:
            self._clear(state)
        keys = [_view_key(view) for view in views]
        missing = {
            key: view for key, view in zip(keys, views, strict=True) if key not in self._rows
        }
        if missing:
            self._add(missing)
        index = torch.tensor([self._rows[key] for key in keys], device=self.device)
        return {name: values[index] for name, values in self._stored.items()}

    def _add(self, missing: dict[bytes, EncodedView]) -> None:
        parts = [self._stored] if self._stored else []
        # Similar lengths go together, so that little of a pass is padding.
        ordered = sorted(missing.items(), key=lambda item: item[1].history_length)
        chunk: list[tuple[bytes, EncodedView]] = []
        with torch.no_grad():
            for position, item in enumerate(ordered):
                chunk.append(item)
                following = ordered[position + 1][1] if position + 1 < len(ordered) else None
                if following is not None:
                    width = following.history_length + FIXED_TOKENS
                    if (len(chunk) + 1) * width <= ENCODING_TOKENS:
                        continue
                parts.append(self._encode([view for _key, view in chunk]))
                for key, _view in chunk:
                    self._rows[key] = len(self._rows)
                chunk = []
        self._stored = {name: torch.cat([part[name] for part in parts]) for name in parts[0]}


class RolloutBatch:
    """The decisions of one update as tensors on the device, moved there once."""

    def __init__(
        self,
        policy: TrainablePolicy,
        views: list[EncodedView],
        selected: list[int],
        critic_inputs: list[CriticInput],
        device: torch.device,
        rollout_encodings: list[RolloutEncoding | None] | None = None,
    ) -> None:
        if not views or not len(views) == len(selected) == len(critic_inputs):
            raise ContractError("each decision needs its view, its action and its critic input")
        self.policy = policy
        self.device = device
        self.views = views
        self.encodings = FrozenEncodings(policy, device)
        self._rollout_rows: list[RolloutEncoding] = []
        self._rollout_tensors: dict[str, torch.Tensor] = {}
        self._rollout_state: tuple | None = None
        if rollout_encodings is not None:
            if len(rollout_encodings) != len(views):
                raise ContractError("rollout encodings do not match decision count")
            if self.encodings.active() and any(entry is not None for entry in rollout_encodings):
                self._retain_rollout_encodings(rollout_encodings)
        batch = collate_demonstrations(views, device, history=False)
        kinds = [view.demonstration.kinds for view in views if view.demonstration is not None]
        self._widths = [len(kind) for kind in kinds]
        if any(not 0 <= row < width for row, width in zip(selected, self._widths, strict=True)):
            raise ContractError("a selected action is out of range")
        self._tensors = {
            name: batch[name]
            for name in ("candidates", "candidate_mask", "phase", "scores", "difficulty")
        }
        self._selected = torch.tensor(selected, device=device)
        self._critic = torch.stack([encode_critic_input(item) for item in critic_inputs]).to(device)

    def _retain_rollout_encodings(self, entries: list[RolloutEncoding | None]) -> None:
        encoder_state = _tensor_state(self.policy.transformer)
        actor_state = _tensor_state(self.policy.actor)
        for view, entry in zip(self.views, entries, strict=True):
            if entry is None:
                raise ContractError("frozen rollout is missing an exact encoder representation")
            group, row = entry.group, entry.row
            if (
                group.policy_id != id(self.policy)
                or group.encoder_state != encoder_state
                or group.actor_state != actor_state
            ):
                raise ContractError("stale or foreign frozen rollout encoding")
            if (
                not 0 <= row < len(group.views)
                or group.views[row] is not view
                or group.view_keys[row] != _rollout_view_key(view)
            ):
                raise ContractError("frozen rollout encoding does not match its decision")
            self._rollout_rows.append(entry)
        names = ("observation", "card_representations", "ownership")
        with torch.no_grad():
            self._rollout_tensors = {
                name: torch.stack([entry.group.tensors[name][entry.row]
                                   for entry in self._rollout_rows]).to(self.device)
                for name in names
            }
        self._rollout_state = encoder_state

    def _exact_encodings(self, index: torch.Tensor) -> dict[str, torch.Tensor]:
        # Actor parameters intentionally change during PPO epochs; encoder parameters must not.
        if not self.encodings.active() or _tensor_state(self.policy.transformer) != self._rollout_state:
            raise ContractError("frozen encoder changed during rollout optimization")
        return {name: value[index] for name, value in self._rollout_tensors.items()}

    def replay_behavior(self, rows: list[int]) -> torch.Tensor | None:
        """Recompute original inference leaves from raw views, for failure diagnostics only."""
        if not self._rollout_rows:
            return None
        if not self.encodings.active() or _tensor_state(self.policy.transformer) != self._rollout_state:
            raise ContractError("cannot replay a changed frozen encoder")
        groups: dict[int, list[ActorScores]] = {}
        result = []
        with torch.no_grad():
            for row in rows:
                entry = self._rollout_rows[row]
                group = entry.group
                key = id(group)
                if key not in groups:
                    if group.actor_state != _tensor_state(self.policy.actor):
                        raise ContractError("cannot replay a changed behavior actor")
                    groups[key] = score_views(self.policy, list(group.views), self.device)
                selected = int(self._selected[row])
                result.append(groups[key][entry.row].log_probs[selected])
        return torch.stack(result)

    def evaluate(self, rows: list[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Log-probability of the chosen action, entropy and value for some of the rows."""
        index = torch.tensor(rows, device=self.device)
        batch = {name: values[index] for name, values in self._tensors.items()}
        width = max(self._widths[row] for row in rows)
        for name in ("candidates", "candidate_mask"):
            batch[name] = batch[name][:, :width]
        encoded = (
            self._exact_encodings(index)
            if self._rollout_rows
            else self.encodings.get([self.views[row] for row in rows])
        )
        logits = score_encoded_batch(self.policy, encoded, batch)
        mask = batch["candidate_mask"]
        log_probs = self.policy.action_log_probs(logits, mask)
        chosen = log_probs.gather(-1, self._selected[index].unsqueeze(-1)).squeeze(-1)
        entropy = -(log_probs.exp() * mask * log_probs).sum(dim=-1)
        return chosen, entropy, self.policy.critic(self._critic[index]).squeeze(-1)
