from __future__ import annotations

import numpy as np

from literature_ai.contracts.catalog import CARD_COUNT
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.observation import AuthorizedObservation
from literature_ai.contracts.outputs import BeliefOutput
from literature_ai.contracts.seats import PLAYER_COUNT
from literature_ai.reasoning.constraints import CONFIRMED, IMPOSSIBLE, ConstraintState
from literature_ai.reasoning.joint import reconstruct_set_beliefs


def apply_constraints_to_logits(logits: np.ndarray, constraints: ConstraintState) -> np.ndarray:
    if logits.shape[-2:] != (CARD_COUNT, PLAYER_COUNT):
        raise ContractError("ownership logits must end with shape [54, 6]")
    masked = np.array(logits, dtype=np.float64, copy=True)
    squeeze = False
    if masked.ndim == 2:
        masked = masked[None, ...]
        squeeze = True
    for card in range(CARD_COUNT):
        if constraints.resolved_mask[card]:
            masked[:, card, :] = 0.0
            continue
        impossible = constraints.matrix[card] == IMPOSSIBLE
        masked[:, card, impossible] = -1e9
        confirmed = np.flatnonzero(constraints.matrix[card] == CONFIRMED)
        if confirmed.size == 1:
            masked[:, card, :] = -1e9
            masked[:, card, int(confirmed[0])] = 0.0
    return masked[0] if squeeze else masked


def masked_softmax(logits: np.ndarray, constraints: ConstraintState) -> np.ndarray:
    masked = apply_constraints_to_logits(logits, constraints)
    squeeze = False
    values = np.array(masked, dtype=np.float64, copy=True)
    if values.ndim == 2:
        values = values[None, ...]
        squeeze = True
    probs = np.zeros_like(values)
    for batch in range(values.shape[0]):
        for card in range(CARD_COUNT):
            if constraints.resolved_mask[card]:
                continue
            row = values[batch, card]
            finite = row > -1e8
            if not np.any(finite):
                continue
            shifted = row[finite] - np.max(row[finite])
            exp = np.exp(shifted)
            probs[batch, card, finite] = exp / exp.sum()
    return probs[0] if squeeze else probs


def reconstruct_beliefs(
    observation: AuthorizedObservation,
    constraints: ConstraintState,
    logits: np.ndarray | None = None,
    sample_seed: int = 0,
) -> BeliefOutput:
    if logits is None:
        logits = np.zeros((CARD_COUNT, PLAYER_COUNT), dtype=np.float64)
    ownership = masked_softmax(logits, constraints)
    set_beliefs, set_available = reconstruct_set_beliefs(
        observation.player_id,
        constraints,
        ownership,
        seed=sample_seed,
    )
    output = BeliefOutput(
        ownership=ownership,
        constraints=constraints.matrix.copy(),
        set_beliefs=set_beliefs,
        set_available=set_available,
        resolved_mask=constraints.resolved_mask.copy(),
        relational=tuple(constraints.relational),
        contradictions=tuple(constraints.contradictions),
    )
    output.validate()
    _validate_probabilities(output)
    return output


def _validate_probabilities(output: BeliefOutput) -> None:
    for card in range(CARD_COUNT):
        row = output.ownership[card]
        if output.resolved_mask[card]:
            if not np.allclose(row, 0.0):
                raise ContractError("resolved cards must have zero ownership probability")
            continue
        if output.contradictions and np.allclose(row, 0.0):
            continue
        if not np.isclose(row.sum(), 1.0, atol=1e-5):
            raise ContractError("unresolved ownership rows must normalize to 1")
        if np.any(row[output.constraints[card] == IMPOSSIBLE] > 1e-8):
            raise ContractError("impossible owners must receive zero probability")
