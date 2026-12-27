from __future__ import annotations

from dataclasses import dataclass, field

from literature_ai.contracts.errors import ContractError


@dataclass
class OpponentSpec:
    opponent_id: str
    kind: str
    checkpoint: str | None = None
    difficulty: int = 100


@dataclass
class OpponentPopulation:
    members: list[OpponentSpec] = field(default_factory=list)

    def add(self, spec: OpponentSpec) -> None:
        if spec.kind not in {"current", "checkpoint", "random", "heuristic"}:
            raise ContractError(f"unsupported opponent kind: {spec.kind}")
        self.members.append(spec)

    def sample(self, index: int) -> OpponentSpec:
        if not self.members:
            raise ContractError("opponent population is empty")
        return self.members[index % len(self.members)]
