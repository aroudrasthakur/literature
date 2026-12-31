"""Plays many independent games at once and scores their decisions together.

Every game has its own engine state, random generators, memories, controllers and
rewards. What happens in a game depends only on its `GameSpec` and the policies,
not on the other games: batches differ from single decisions only by rounding.

The engine processes work at the same time, and their answers are used in a fixed
order, so a run with the same settings repeats exactly. A game that ends makes room
for the next one at once, so games never wait for the end of others.
"""

from __future__ import annotations

import random
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import torch

from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.seats import SEAT_IDS
from literature_ai.environments.bridge import RESPONSE_SECONDS, BridgePool, EngineBridge
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training.config import TrainingConfig
from literature_ai.training.policy_batch import ActorScores, score_views
from literature_ai.training.rewards import RewardConfig, RewardTracker
from literature_ai.training.rollout_buffer import DecisionRecord, RolloutBuffer
from literature_ai.training.rollouts import (
    PendingDecision,
    acting_policy,
    choose_action,
    critic_from_bridge,
    engine_action,
    fill_values,
    policy_values,
    prepare_decision,
    record_memory,
    record_statuses,
)


def seat_generators(seed: int) -> dict[str, random.Random]:
    """The generators of one game, as a single rollout draws them from its seed."""
    rng = random.Random(seed)
    return {seat: random.Random(rng.randint(0, 2**31 - 1)) for seat in SEAT_IDS}


@dataclass
class GameSpec:
    """Everything that decides how one game is played."""

    seed: int
    game_id: str
    ratings: dict[str, int]
    # Seats without a controller or a script are played by the current policy.
    controllers: dict[str, Any] = field(default_factory=dict)
    # Seats that a generator policy plays inside the engine process.
    scripts: dict[str, str] = field(default_factory=dict)
    # Seats whose decisions are trained on.
    learners: frozenset[str] = frozenset(SEAT_IDS)
    rngs: dict[str, random.Random] | None = None

    def validate(self) -> None:
        if set(self.ratings) != set(SEAT_IDS):
            raise ContractError("a game needs a rating for every seat")
        if self.learners & set(self.scripts) or set(self.controllers) & set(self.scripts):
            raise ContractError("a scripted seat cannot have a controller or be trained")


@dataclass
class CollectionStats:
    """How a collection used the policy networks."""

    decisions: int = 0
    batches: int = 0
    seconds: float = 0.0
    # Time spent waiting for engine answers, and in the networks.
    bridge_seconds: float = 0.0
    inference_seconds: float = 0.0

    @property
    def mean_batch(self) -> float:
        return self.decisions / self.batches if self.batches else 0.0


class _Game:
    """One running game."""

    def __init__(
        self, spec: GameSpec, tracker: RewardTracker, version: str, keep_observations: bool
    ) -> None:
        spec.validate()
        self.spec = spec
        self.tracker = tracker
        self.keep_observations = keep_observations
        self.rngs = spec.rngs or seat_generators(spec.seed)
        self.buffer = RolloutBuffer(version)
        self.record: DecisionRecord | None = None
        self.critic: dict[str, Any] = {}
        self.boundary: dict[str, Any] | None = None

    def opening(self, limit: int) -> dict[str, Any]:
        return {
            "op": "open",
            "seed": self.spec.seed,
            "gameId": self.spec.game_id,
            "ratings": [self.spec.ratings[seat] for seat in SEAT_IDS],
            "scripts": [self.spec.scripts.get(seat) for seat in SEAT_IDS],
            "limit": limit,
        }

    def accept(
        self, answer: dict[str, Any], policy: TrainablePolicy, limit: int
    ) -> PendingDecision | None:
        """Take in what happened since the last move. Returns the next decision, if any."""
        if "transitions" in answer:
            record_statuses(self.buffer, answer["transitions"], self.tracker, limit)
        if self.record is not None:
            last = self.buffer.public_log[-1]
            self.record.terminated = bool(last["finished"])
            self.record.truncated = not last["finished"] and self.buffer.transition_count >= limit
            self.buffer.add(self.record)
            self.record = None
        following = answer.get("next")
        if following is None:
            self.boundary = answer
            return None
        self.critic = following["critic"]
        seat = following["seat"]
        return prepare_decision(
            seat,
            int(following["nowMs"]),
            self.buffer.transition_count,
            following["actorInput"],
            acting_policy(self.spec.controllers.get(seat), policy),
        )

    def choose(
        self, pending: PendingDecision, scores: ActorScores | None, device: torch.device
    ) -> dict[str, Any]:
        seat = pending.seat
        self.record = choose_action(
            pending,
            scores,
            self.spec.controllers.get(seat),
            self.rngs[seat],
            seat in self.spec.learners,
            device,
            game_id=self.spec.game_id,
            policy_version=self.buffer.policy_version,
            decision_index=len(self.buffer.records),
            difficulty=self.spec.ratings[seat],
            sample_seed=self.spec.seed,
        )
        # Only these decisions are trained on, so only they need a value.
        if self.record.current_policy:
            self.record.critic_input = self.critic
        action = engine_action(self.record)
        if not self.keep_observations:
            # Training reads the encoded view. Many games of raw histories would fill the RAM.
            self.record.observation = {}
        return {"op": "play", "seat": seat, "action": action}

    def finish(self, policy: TrainablePolicy, limit: int, device: torch.device) -> RolloutBuffer:
        buffer, answer = self.buffer, self.boundary
        if answer is None:
            raise ContractError("a game was closed before it stopped")
        buffer.terminated = bool(buffer.public_log and buffer.public_log[-1]["finished"])
        buffer.truncated = not buffer.terminated
        if buffer.terminated:
            buffer.boundary_reason = "terminated"
        else:
            capped = buffer.transition_count >= limit
            buffer.boundary_reason = "transition_cap" if capped else "decision_cap"
            if self.spec.learners:
                buffer.bootstrap_critic_inputs = dict(zip(SEAT_IDS, answer["critics"], strict=True))
                values = policy_values(
                    policy,
                    [
                        critic_from_bridge(payload, self.spec.ratings[seat] / 100.0)
                        for seat, payload in buffer.bootstrap_critic_inputs.items()
                    ],
                    device,
                )
                buffer.bootstrap_values = dict(zip(SEAT_IDS, values, strict=True))
        buffer.match_difficulties = dict(self.spec.ratings)
        record_memory(buffer, answer["memory"])
        return buffer


class ParallelCollector:
    """Engine processes that together hold `environments` running games."""

    def __init__(
        self,
        environments: int,
        workers: int,
        max_transitions: int,
        timeout: float = RESPONSE_SECONDS,
    ) -> None:
        if environments < 1:
            raise ContractError("the number of environments must be positive")
        self.environments = environments
        self.max_transitions = max_transitions
        self.stats = CollectionStats()
        self._failed = False
        self.pool = BridgePool(min(workers, environments), timeout)

    def close(self) -> None:
        self.pool.close()

    def collect(
        self,
        specs: list[GameSpec],
        policy: TrainablePolicy,
        config: TrainingConfig,
        policy_version: str,
        device: torch.device,
        deadline: float | None = None,
    ) -> list[RolloutBuffer] | None:
        """Play all games with fixed weights and return them in the order of `specs`.

        Returns None when the deadline passes first. Nothing of the games is kept
        then, because leaving out only the long ones would bias the rest.
        """
        if self._failed:
            raise ContractError("the collector failed before and cannot be used again")
        self.stats = CollectionStats()
        started = time.perf_counter()
        self._failed = True
        buffers = self._play(specs, policy, config, policy_version, device, deadline)
        self._failed = False
        if buffers is not None:
            learned = [record for item in buffers for record in item.current_policy_records()]
            fill_values(policy, learned, device)
        self.stats.seconds = time.perf_counter() - started
        return buffers

    def _play(
        self,
        specs: list[GameSpec],
        policy: TrainablePolicy,
        config: TrainingConfig,
        policy_version: str,
        device: torch.device,
        deadline: float | None,
    ) -> list[RolloutBuffer] | None:
        rewards = RewardConfig.load(config.reward_config)
        limit = self.max_transitions
        policy.set_eval_mode()
        for spec in specs:
            for controller in spec.controllers.values():
                if isinstance(getattr(controller, "policy", None), TrainablePolicy):
                    controller.policy.set_eval_mode()
        waiting = deque(enumerate(specs))
        finished: dict[int, RolloutBuffer] = {}
        running: dict[int, tuple[int, _Game]] = {}

        def start(env: int) -> dict[str, Any] | None:
            """The request that opens the next waiting game in an environment."""
            if not waiting:
                running.pop(env, None)
                return None
            index, spec = waiting.popleft()
            game = _Game(spec, RewardTracker(rewards), policy_version, config.aux_belief_coef > 0)
            running[env] = (index, game)
            return {**game.opening(limit), "env": env}

        opening = [start(env) for env in range(self.environments)]
        requests = [request for request in opening if request is not None]
        while requests:
            answers = self._exchange(requests)
            if deadline is not None and time.time() > deadline:
                return None
            requests = []
            pending: list[tuple[int, _Game, PendingDecision]] = []
            for env, answer in answers:
                index, game = running[env]
                decision = game.accept(answer, policy, limit)
                if decision is None:
                    finished[index] = game.finish(policy, limit, device)
                    request = start(env)
                    if request is not None:
                        requests.append(request)
                elif len(game.buffer.records) >= config.max_decisions:
                    requests.append({"op": "boundary", "env": env})
                else:
                    pending.append((env, game, decision))
            scores = self._score(
                [decision for _env, _game, decision in pending], device,
                retain_policy=policy if config.freeze_belief_encoder else None,
            )
            for (env, game, decision), score in zip(pending, scores, strict=True):
                requests.append({**game.choose(decision, score, device), "env": env})
        return [finished[index] for index in range(len(specs))]

    def _exchange(self, requests: list[dict[str, Any]]) -> list[tuple[int, dict[str, Any]]]:
        """Let all processes work at once, and return every answer with its environment."""
        before = time.perf_counter()
        asked: list[tuple[EngineBridge, list[int]]] = []
        for worker, bridge in enumerate(self.pool.bridges):
            own = [item for item in requests if item["env"] % len(self.pool) == worker]
            if own:
                bridge.send_batch(own)
                asked.append((bridge, [item["env"] for item in own]))
        answers = [
            pair
            for bridge, environments in asked
            for pair in zip(environments, bridge.receive_batch(environments), strict=True)
        ]
        self.stats.bridge_seconds += time.perf_counter() - before
        return answers

    def _score(
        self, decisions: list[PendingDecision], device: torch.device,
        retain_policy: TrainablePolicy | None = None,
    ) -> list[ActorScores | None]:
        """Score all decisions of each policy together. Random seats need no scores."""
        before = time.perf_counter()
        scores: list[ActorScores | None] = [None] * len(decisions)
        groups: dict[int, list[int]] = {}
        for position, decision in enumerate(decisions):
            if decision.policy is not None:
                groups.setdefault(id(decision.policy), []).append(position)
        for positions in groups.values():
            shared = decisions[positions[0]].policy
            views = [decisions[position].view for position in positions]
            if shared is None or any(view is None for view in views):
                raise ContractError("a decision was not encoded for its policy")
            results = score_views(
                shared, [view for view in views if view is not None], device,
                retain_encoding=shared is retain_policy,
            )
            for position, result in zip(positions, results, strict=True):
                scores[position] = result
            self.stats.decisions += len(positions)
            self.stats.batches += 1
        self.stats.inference_seconds += time.perf_counter() - before
        return scores
