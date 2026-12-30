from __future__ import annotations

import random
from typing import Any

import torch

from literature_ai.contracts.actions import enumerate_legal_candidates
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.memory import DifficultyConfig
from literature_ai.contracts.observation import parse_observation
from literature_ai.contracts.seats import SEAT_IDS, team_of
from literature_ai.inference.agent import LiteratureAgent
from literature_ai.memory.store import SeatMemory
from literature_ai.models.config import ModelConfig
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training.checkpoints import (
    check_actor_ownership_semantics,
    load_training_checkpoint,
)
from literature_ai.training.config import TrainingConfig
from literature_ai.training.controllers import (
    NeuralPolicyController,
    PolicyCache,
    RandomLegalController,
)
from literature_ai.training.difficulty import DifficultySampler, assign_match_difficulties
from literature_ai.training.population import OpponentPopulation, OpponentSpec


class RandomLegalAgent:
    def __init__(self, seat_id: str, rng: random.Random) -> None:
        self.seat_id = seat_id
        self.rng = rng

    def select_action(self, observation_payload: dict[str, Any]) -> dict[str, Any] | None:
        observation = parse_observation(observation_payload)
        candidates = enumerate_legal_candidates(observation)
        if not candidates:
            return None
        return candidates[self.rng.randrange(len(candidates))].payload

    def select_index(
        self,
        observation_payload: dict[str, Any],
        candidates: list,
        rng: random.Random,
    ) -> int:
        del observation_payload
        if not candidates:
            raise ContractError("random agent received an empty candidate list")
        return rng.randrange(len(candidates))


def build_seat_agents(
    seed: int,
    difficulty: int,
    config: ModelConfig | None = None,
    difficulty_by_seat: dict[str, int] | None = None,
) -> dict[str, LiteratureAgent]:
    ratings = difficulty_by_seat or {}
    first_rating = int(ratings.get("A1", difficulty))
    shared = LiteratureAgent.create("A1", first_rating, seed, config)
    agents = {"A1": shared}
    for index, seat in enumerate(SEAT_IDS[1:], start=1):
        agent = LiteratureAgent.create(
            seat, int(ratings.get(seat, difficulty)), seed + index, config
        )
        agent.transformer = shared.transformer
        agent.actor = shared.actor
        agent.critic = shared.critic
        agents[seat] = agent
    return agents


def rotate_seats(offset: int) -> tuple[str, ...]:
    return SEAT_IDS[offset % len(SEAT_IDS) :] + SEAT_IDS[: offset % len(SEAT_IDS)]


def rotate_teams(swap: bool) -> dict[str, str]:
    if not swap:
        return {seat: team_of(seat) for seat in SEAT_IDS}
    return {seat: ("B" if team_of(seat) == "A" else "A") for seat in SEAT_IDS}


def assign_match_controllers(
    population: OpponentPopulation,
    game_index: int,
    rotation: int = 0,
    rng: random.Random | None = None,
) -> dict[str, OpponentSpec]:
    seats = rotate_seats(rotation)
    assignment: dict[str, OpponentSpec] = {}
    for index, seat in enumerate(seats):
        assignment[seat] = population.sample(game_index + index, rng)
    return assignment


def current_policy_seats(assignment: dict[str, OpponentSpec]) -> set[str]:
    return {seat for seat, spec in assignment.items() if spec.kind == "current"}


def sample_match_kind(population: OpponentPopulation, index: int) -> str:
    return population.sample(index).kind


def mixed_difficulty_assignment(base: int, offsets: dict[str, int]) -> dict[str, int]:
    ratings = {}
    for seat in SEAT_IDS:
        rating = base + offsets.get(seat, 0)
        ratings[seat] = min(100, max(0, rating))
    return ratings


def load_frozen_policy(checkpoint: str, device: torch.device) -> TrainablePolicy:
    payload = load_training_checkpoint(checkpoint)
    check_actor_ownership_semantics(payload)
    model_config = ModelConfig.from_dict(payload["modelConfig"])
    agents = build_seat_agents(0, 100, model_config)
    policy = TrainablePolicy(agents["A1"].transformer, agents["A1"].actor, agents["A1"].critic)
    policy.transformer.load_state_dict(payload["transformer"])
    policy.actor.load_state_dict(payload["actor"])
    policy.critic.load_state_dict(payload["critic"])
    policy.set_eval_mode()
    for parameter in policy.parameters():
        parameter.requires_grad = False
    policy.to(device)
    return policy


def _apply_difficulty(agent: LiteratureAgent, rating: int) -> None:
    agent.difficulty = DifficultyConfig(rating)
    agent.difficulty.validate()
    agent.memory = SeatMemory(agent.seat_id, agent.difficulty, agent.seed, agent.memory.config)


def build_match_runtime(
    assignment: dict[str, OpponentSpec],
    current_policy: TrainablePolicy,
    current_agents: dict[str, LiteratureAgent],
    config: TrainingConfig,
    device: torch.device,
    frozen_cache: dict[str, TrainablePolicy] | PolicyCache,
    seat_rngs: dict[str, random.Random],
    difficulties: dict[str, int] | None = None,
    allow_zero_current: bool = False,
) -> tuple[dict[str, LiteratureAgent], dict[str, Any], set[str]]:
    agents: dict[str, LiteratureAgent] = {}
    controllers: dict[str, Any] = {}
    controlled = current_policy_seats(assignment)
    if not controlled and not allow_zero_current:
        raise ContractError("match assignment has no current-policy seats")
    ratings = difficulties or {
        seat: (
            assignment[seat].difficulty
            if assignment[seat].kind != "current"
            else config.seat_difficulty(seat)
        )
        for seat in SEAT_IDS
    }
    cache = frozen_cache if isinstance(frozen_cache, PolicyCache) else None
    legacy_cache = None if cache is not None else frozen_cache
    if cache is not None:
        cache.unpin_all()
    for index, seat in enumerate(SEAT_IDS):
        spec = assignment[seat]
        rating = int(ratings[seat])
        if spec.kind == "current":
            agent = current_agents[seat]
            _apply_difficulty(agent, rating)
            agents[seat] = agent
            controllers[seat] = NeuralPolicyController(
                seat,
                current_policy,
                rating,
                "current",
                "current",
                "current",
                True,
            )
            continue
        if spec.kind == "random":
            agent = LiteratureAgent(
                seat,
                rating,
                config.seed + 100 + index,
                current_agents["A1"].transformer,
                current_agents["A1"].actor,
                current_agents["A1"].critic,
                current_agents["A1"].config,
            )
            controllers[seat] = RandomLegalController(seat, rating, spec.opponent_id)
            agents[seat] = agent
            continue
        agent = LiteratureAgent(
            seat,
            rating,
            config.seed + 100 + index,
            current_agents["A1"].transformer,
            current_agents["A1"].actor,
            current_agents["A1"].critic,
            current_agents["A1"].config,
        )
        if spec.kind == "checkpoint":
            if spec.checkpoint is None:
                raise ContractError("checkpoint opponent is missing a path")
            frozen = None
            if cache is not None:
                frozen = cache.get(spec.checkpoint)
                if frozen is None:
                    frozen = load_frozen_policy(spec.checkpoint, device)
                    cache.put(spec.checkpoint, frozen)
                cache.pin(spec.checkpoint)
            else:
                assert legacy_cache is not None
                if spec.checkpoint not in legacy_cache:
                    legacy_cache[spec.checkpoint] = load_frozen_policy(spec.checkpoint, device)
                frozen = legacy_cache[spec.checkpoint]
            agent.transformer = frozen.transformer
            agent.actor = frozen.actor
            agent.critic = frozen.critic
            controllers[seat] = NeuralPolicyController(
                seat,
                frozen,
                rating,
                spec.opponent_id,
                spec.policy_version,
                "checkpoint",
                False,
            )
            agents[seat] = agent
            continue
        if spec.kind == "heuristic":
            raise ContractError("heuristic agents are not implemented")
        raise ContractError(f"unsupported opponent kind: {spec.kind}")
    del seat_rngs
    return agents, controllers, controlled


def sample_assignment_with_difficulties(
    population: OpponentPopulation,
    config: TrainingConfig,
    game_index: int,
    sampler: DifficultySampler,
    rng: random.Random,
    curriculum_difficulty: int | None = None,
) -> tuple[dict[str, OpponentSpec], dict[str, int]]:
    assignment = assign_match_controllers(population, game_index, rotation=game_index, rng=rng)
    difficulties = assign_match_difficulties(config, assignment, sampler, curriculum_difficulty)
    return assignment, difficulties
