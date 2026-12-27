from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from literature_ai.contracts.errors import ContractError

SUPPORTED_SCENARIOS = (
    "progressive_opponent_threat",
    "uncertain_dangerous_opponent",
    "confirmed_dangerous_opponent",
    "risk_sensitive_target",
    "teammate_opportunity",
    "multiple_set_acquisition",
    "strategic_sacrifice",
    "forced_endgame_win",
    "immediate_losing_sacrifice",
    "weak_teammate_knowledge",
    "opponent_match_point",
    "declaration_uncertainty",
    "selective_forgetting",
)


@dataclass(frozen=True)
class CurriculumConfig:
    name: str
    normal_self_play_fraction: float
    curriculum_fraction: float
    scenarios: tuple[str, ...]
    min_evaluation_matches: int = 2
    progression_win_rate: float = 0.0
    stages: tuple[str, ...] = ("random", "mixed", "historical")

    def validate(self) -> None:
        if self.curriculum_fraction > 0.2:
            raise ContractError("curriculum fraction must remain rare relative to self-play")
        if abs((self.normal_self_play_fraction + self.curriculum_fraction) - 1.0) > 1e-6:
            raise ContractError("curriculum fractions must sum to 1")
        unknown = [name for name in self.scenarios if name not in SUPPORTED_SCENARIOS]
        if unknown:
            raise ContractError(f"unsupported curriculum scenarios: {unknown}")
        if self.min_evaluation_matches < 1:
            raise ContractError("curriculum progression requires evaluation matches")
        if self.progression_win_rate < 0.0 or self.progression_win_rate > 1.0:
            raise ContractError("curriculum progression win rate must be between 0 and 1")

    @classmethod
    def load(cls, name: str, root: Path | None = None) -> CurriculumConfig:
        base = root or Path(__file__).resolve().parents[2] / "configs" / "curriculum"
        payload = json.loads((base / f"{name}.json").read_text(encoding="utf-8"))
        config = cls(
            name=str(payload["name"]),
            normal_self_play_fraction=float(payload["normalSelfPlayFraction"]),
            curriculum_fraction=float(payload["curriculumFraction"]),
            scenarios=tuple(payload.get("scenarios", [])),
            min_evaluation_matches=int(payload.get("minEvaluationMatches", 2)),
            progression_win_rate=float(payload.get("progressionWinRate", 0.0)),
            stages=tuple(payload.get("stages", ["random", "mixed", "historical"])),
        )
        config.validate()
        return config


@dataclass(frozen=True)
class ScenarioFixture:
    scenario_id: str
    description: str
    preferred_action: str | None = None


def load_scenario_fixtures(path: str | Path) -> list[ScenarioFixture]:
    file_path = Path(path)
    if not file_path.exists():
        raise ContractError(f"curriculum fixture file is missing: {file_path}")
    payload = json.loads(file_path.read_text(encoding="utf-8"))
    fixtures = []
    for item in payload.get("fixtures", []):
        scenario_id = str(item["scenarioId"])
        if scenario_id not in SUPPORTED_SCENARIOS:
            raise ContractError(f"unsupported curriculum scenario: {scenario_id}")
        if item.get("preferredAction"):
            raise ContractError("curriculum fixtures must not hardcode preferred actions")
        fixtures.append(
            ScenarioFixture(
                scenario_id=scenario_id,
                description=str(item.get("description", "")),
            )
        )
    return fixtures


@dataclass
class CurriculumScheduler:
    config: CurriculumConfig
    _index: int = 0
    stage_index: int = 0
    evaluation_matches: int = 0
    evaluation_wins: int = 0
    history: list[dict[str, float | int | str]] = field(default_factory=list)

    def next_mode(self, draw: float) -> str:
        if draw < self.config.curriculum_fraction and self.config.scenarios:
            scenario = self.config.scenarios[self._index % len(self.config.scenarios)]
            self._index += 1
            return scenario
        return "self_play"

    def current_stage(self) -> str:
        return self.config.stages[min(self.stage_index, len(self.config.stages) - 1)]

    def record_evaluation(self, matches: int, wins: int) -> bool:
        if matches < 1:
            raise ContractError("curriculum evaluation requires completed matches")
        self.evaluation_matches += matches
        self.evaluation_wins += wins
        self.history.append(
            {
                "matches": matches,
                "wins": wins,
                "stage": self.current_stage(),
            }
        )
        if self.evaluation_matches < self.config.min_evaluation_matches:
            return False
        win_rate = self.evaluation_wins / self.evaluation_matches
        if win_rate < self.config.progression_win_rate:
            return False
        if self.stage_index + 1 >= len(self.config.stages):
            return False
        self.stage_index += 1
        self.evaluation_matches = 0
        self.evaluation_wins = 0
        return True

    def state(self) -> dict[str, int | str | list]:
        return {
            "index": self._index,
            "name": self.config.name,
            "stageIndex": self.stage_index,
            "evaluationMatches": self.evaluation_matches,
            "evaluationWins": self.evaluation_wins,
            "history": list(self.history),
        }

    def restore(self, payload: dict[str, int | str | list]) -> None:
        self._index = int(payload.get("index", 0))
        self.stage_index = int(payload.get("stageIndex", 0))
        self.evaluation_matches = int(payload.get("evaluationMatches", 0))
        self.evaluation_wins = int(payload.get("evaluationWins", 0))
        history = payload.get("history", [])
        if isinstance(history, list):
            self.history = list(history)
