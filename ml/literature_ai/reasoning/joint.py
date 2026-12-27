from __future__ import annotations

import numpy as np

from literature_ai.contracts.catalog import CARD_COUNT, cards_in_set, set_index
from literature_ai.contracts.seats import PLAYER_COUNT, seat_index, team_of
from literature_ai.reasoning.constraints import CONFIRMED, IMPOSSIBLE, ConstraintState

OWN_TEAM = 0
CONTESTED = 1
OPPONENT_TEAM = 2


def reconstruct_set_beliefs(
    observation_player_id: str,
    constraints: ConstraintState,
    ownership: np.ndarray,
    sample_budget: int = 24,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    beliefs = np.zeros((9, 3), dtype=np.float64)
    available = np.zeros(9, dtype=bool)
    own_team = team_of(observation_player_id)
    rng = np.random.default_rng(seed)
    for set_id in range(1, 10):
        index = set_index(set_id)
        card_indices = [_card_index(card_id) for card_id in cards_in_set(set_id)]
        if all(constraints.resolved_mask[card] for card in card_indices):
            continue
        if any(np.all(constraints.matrix[card] == IMPOSSIBLE) for card in card_indices):
            available[index] = False
            continue
        proven = _prove_set(card_indices, constraints, own_team)
        if proven is not None:
            beliefs[index, proven] = 1.0
            available[index] = True
            continue
        samples = _sample_joint(
            card_indices,
            constraints,
            ownership,
            sample_budget,
            rng,
        )
        if samples is None:
            available[index] = False
            continue
        counts = np.zeros(3, dtype=np.float64)
        for assignment in samples:
            teams = {team_of(_player_id(owner)) for owner in assignment}
            if teams == {own_team}:
                counts[OWN_TEAM] += 1
            elif teams == {"A", "B"}:
                counts[CONTESTED] += 1
            else:
                counts[OPPONENT_TEAM] += 1
        beliefs[index] = counts / max(1, len(samples))
        available[index] = True
    return beliefs, available


def _prove_set(
    card_indices: list[int],
    constraints: ConstraintState,
    own_team: str,
) -> int | None:
    possible_teams: list[set[str]] = []
    confirmed_teams: list[str] = []
    for card in card_indices:
        if constraints.resolved_mask[card]:
            return None
        owners = [
            owner for owner in range(PLAYER_COUNT) if constraints.matrix[card, owner] != IMPOSSIBLE
        ]
        if not owners:
            return None
        possible_teams.append({team_of(_player_id(owner)) for owner in owners})
        confirmed = np.flatnonzero(constraints.matrix[card] == CONFIRMED)
        if confirmed.size == 1:
            confirmed_teams.append(team_of(_player_id(int(confirmed[0]))))
    if all(teams == {own_team} for teams in possible_teams):
        return OWN_TEAM
    opponent = "B" if own_team == "A" else "A"
    if all(teams == {opponent} for teams in possible_teams):
        return OPPONENT_TEAM
    if own_team in confirmed_teams and opponent in confirmed_teams:
        return CONTESTED
    return None


def _sample_joint(
    card_indices: list[int],
    constraints: ConstraintState,
    ownership: np.ndarray,
    sample_budget: int,
    rng: np.random.Generator,
) -> list[tuple[int, ...]] | None:
    samples: list[tuple[int, ...]] = []
    attempts = 0
    max_attempts = sample_budget * 16
    while len(samples) < sample_budget and attempts < max_attempts:
        attempts += 1
        assignment = _sample_feasible_assignment(card_indices, constraints, ownership, rng)
        if assignment is not None:
            samples.append(assignment)
    if len(samples) < max(4, sample_budget // 3):
        return None
    return samples


def _sample_feasible_assignment(
    card_indices: list[int],
    constraints: ConstraintState,
    ownership: np.ndarray,
    rng: np.random.Generator,
) -> tuple[int, ...] | None:
    remaining = constraints.card_counts.astype(np.int16).copy()
    assignment: list[int] = []
    for card in card_indices:
        owners = [
            owner
            for owner in range(PLAYER_COUNT)
            if constraints.matrix[card, owner] != IMPOSSIBLE and remaining[owner] > 0
        ]
        if not owners:
            return None
        confirmed = [owner for owner in owners if constraints.matrix[card, owner] == CONFIRMED]
        if confirmed:
            chosen = confirmed[0]
        else:
            weights = np.array([max(float(ownership[card, owner]), 1e-6) for owner in owners])
            weights = weights / weights.sum()
            chosen = int(rng.choice(owners, p=weights))
        assignment.append(chosen)
        remaining[chosen] -= 1
    if len(assignment) != len(card_indices):
        return None
    return tuple(assignment)


def _card_index(card_id: str) -> int:
    from literature_ai.contracts.catalog import card_index

    return card_index(card_id)


def _player_id(owner: int) -> str:
    from literature_ai.contracts.seats import SEAT_IDS

    return SEAT_IDS[owner]


_ = (CARD_COUNT, seat_index)
