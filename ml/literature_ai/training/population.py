from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from literature_ai.contracts.errors import ContractError

SUPPORTED_OPPONENT_KINDS = ("current", "checkpoint", "random", "heuristic")
# Policies of the dataset generator, which plays them inside the engine process.
RANDOM_POLICY = "random-legal"
HEURISTIC_POLICIES = (
    "heuristic-basic",
    "heuristic-balanced",
    "heuristic-bold",
    "heuristic-cautious",
)


@dataclass
class OpponentSpec:
    opponent_id: str
    kind: str
    checkpoint: str | None = None
    difficulty: int = 100
    weight: float = 1.0
    policy_version: str = "unspecified"
    # The generator policy of a heuristic opponent.
    policy: str | None = None

    def validate(self) -> None:
        if self.kind not in SUPPORTED_OPPONENT_KINDS:
            raise ContractError(f"unsupported opponent kind: {self.kind}")
        if self.kind == "heuristic" and self.policy not in HEURISTIC_POLICIES:
            raise ContractError(f"heuristic opponents need a policy from {HEURISTIC_POLICIES}")
        if self.kind == "checkpoint" and not self.checkpoint:
            raise ContractError("checkpoint opponents require a checkpoint path")
        if self.difficulty < 0 or self.difficulty > 100:
            raise ContractError("opponent difficulty must be between 0 and 100")
        if self.weight < 0.0:
            raise ContractError("opponent sampling weight cannot be negative")


@dataclass
class OpponentPopulation:
    members: list[OpponentSpec] = field(default_factory=list)
    max_size: int = 8
    snapshot_frequency: int = 1
    policy_version: str = "current"

    def add(self, spec: OpponentSpec) -> None:
        spec.validate()
        if any(member.opponent_id == spec.opponent_id for member in self.members):
            raise ContractError(f"duplicate opponent id: {spec.opponent_id}")
        if len(self.members) >= self.max_size:
            raise ContractError("opponent population is at capacity")
        self.members.append(spec)

    def sample(self, index: int, rng: random.Random | None = None) -> OpponentSpec:
        if not self.members:
            raise ContractError("opponent population is empty")
        weights = [member.weight for member in self.members]
        if sum(weights) <= 0:
            raise ContractError("opponent population has no positive sampling weight")
        if rng is None:
            return self.members[index % len(self.members)]
        draw = rng.random() * sum(weights)
        cumulative = 0.0
        for member, weight in zip(self.members, weights, strict=True):
            cumulative += weight
            if draw <= cumulative:
                return member
        return self.members[-1]

    def register_snapshot(
        self,
        opponent_id: str,
        checkpoint: str,
        policy_version: str,
        difficulty: int = 100,
        weight: float = 1.0,
    ) -> None:
        current = [member for member in self.members if member.kind != "checkpoint"]
        historical = [member for member in self.members if member.kind == "checkpoint"]
        if len(current) + len(historical) + 1 > self.max_size:
            self.prune(keep=max(self.max_size - len(current) - 1, 0))
        self.add(
            OpponentSpec(
                opponent_id=opponent_id,
                kind="checkpoint",
                checkpoint=checkpoint,
                difficulty=difficulty,
                weight=weight,
                policy_version=policy_version,
            )
        )

    def prune(self, keep: int) -> None:
        current = [member for member in self.members if member.kind != "checkpoint"]
        historical = [member for member in self.members if member.kind == "checkpoint"]
        retained = historical[-keep:]
        self.members = current + retained

    def state(self) -> dict[str, Any]:
        return {
            "maxSize": self.max_size,
            "snapshotFrequency": self.snapshot_frequency,
            "policyVersion": self.policy_version,
            "members": [
                {
                    "opponentId": member.opponent_id,
                    "kind": member.kind,
                    "checkpoint": member.checkpoint,
                    "difficulty": member.difficulty,
                    "weight": member.weight,
                    "policyVersion": member.policy_version,
                    **({"policy": member.policy} if member.policy else {}),
                }
                for member in self.members
            ],
        }

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.state(), indent=2), encoding="utf-8")

    @classmethod
    def from_state(cls, payload: dict[str, Any]) -> OpponentPopulation:
        population = cls(
            max_size=int(payload.get("maxSize", 8)),
            snapshot_frequency=int(payload.get("snapshotFrequency", 1)),
            policy_version=str(payload.get("policyVersion", "current")),
        )
        for item in payload.get("members", []):
            population.add(
                OpponentSpec(
                    opponent_id=str(item["opponentId"]),
                    kind=str(item["kind"]),
                    checkpoint=item.get("checkpoint"),
                    difficulty=int(item.get("difficulty", 100)),
                    weight=float(item.get("weight", 1.0)),
                    policy_version=str(item.get("policyVersion", "unspecified")),
                    policy=item.get("policy"),
                )
            )
        return population

    @classmethod
    def load(cls, path: str | Path) -> OpponentPopulation:
        file_path = Path(path)
        if not file_path.exists():
            raise ContractError(f"opponent population is missing: {file_path}")
        return cls.from_state(json.loads(file_path.read_text(encoding="utf-8")))


def default_self_play_population() -> OpponentPopulation:
    population = OpponentPopulation()
    population.add(OpponentSpec("current", "current", policy_version="current"))
    population.add(OpponentSpec("random-legal", "random", weight=0.5))
    return population
