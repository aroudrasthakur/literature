"""Checks that MAPPO can start from an imitation checkpoint, before a long run does.

    python -m literature_ai.training.checkpoint_check --checkpoint imitation.pt --device cuda

The file is compared with the network it describes, loaded in the way the trainer loads
it, and used for one real update on complete games in a temporary folder. The checkpoint
itself is only read. The command prints a report and fails when it lists a problem.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

import torch

from literature_ai.contracts.errors import ContractError
from literature_ai.models.config import ModelConfig
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training.checkpoints import (
    check_actor_ownership_semantics,
    load_training_checkpoint,
)
from literature_ai.training.config import TrainingConfig
from literature_ai.training.runner import _load_stage_policy, run_mappo
from literature_ai.training.self_play import build_seat_agents

PARTS = ("transformer", "actor", "critic")
TRANSITIONS = 2000


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _policy(config: ModelConfig, seed: int) -> TrainablePolicy:
    first = build_seat_agents(seed, 100, config)["A1"]
    return TrainablePolicy(first.transformer, first.actor, first.critic)


def compare_parameters(
    expected: dict[str, torch.Tensor], found: dict[str, torch.Tensor]
) -> dict[str, Any]:
    """Every difference between the parameters of a network and those in a file."""
    shared = sorted(expected.keys() & found.keys())
    return {
        "tensors": len(found),
        "parameters": sum(value.numel() for value in found.values()),
        "missing": sorted(expected.keys() - found.keys()),
        "unexpected": sorted(found.keys() - expected.keys()),
        "wrongShape": [
            f"{name}: {tuple(found[name].shape)}, expected {tuple(expected[name].shape)}"
            for name in shared
            if found[name].shape != expected[name].shape
        ],
        "nonfinite": [name for name in shared if not torch.isfinite(found[name]).all()],
    }


def _same(left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]) -> bool:
    return left.keys() == right.keys() and all(
        torch.equal(value.cpu(), right[name].cpu()) for name, value in left.items()
    )


def check_checkpoint(checkpoint: str | Path, device: str = "cpu", games: int = 2) -> dict[str, Any]:
    path = Path(checkpoint)
    payload = load_training_checkpoint(path)
    before = _digest(path)
    saved = payload.get("trainingConfig") or {}
    problems: list[str] = []
    warnings: list[str] = []
    report: dict[str, Any] = {
        "file": path.name,
        "sha256": before,
        "stage": payload.get("stage"),
        "step": payload["step"],
        "device": device,
        "problems": problems,
        "warnings": warnings,
    }
    if payload.get("stage") != "imitation":
        problems.append(f"MAPPO starts from an imitation checkpoint, not {payload.get('stage')}")
    try:
        check_actor_ownership_semantics(payload)
    except ContractError as error:
        problems.append(str(error))
    if not (payload.get("extras") or {}).get("dataFingerprints"):
        warnings.append("the file names no dataset, so it looks like a test and not a real run")
    model = ModelConfig.from_dict(payload["modelConfig"])
    report["model"] = model.to_dict()
    fresh = _policy(model, int(saved.get("seed", 0)))
    for part in PARTS:
        found = compare_parameters(getattr(fresh, part).state_dict(), payload[part])
        report[part] = found
        for name in ("missing", "unexpected", "wrongShape", "nonfinite"):
            if found[name]:
                problems.append(f"{part}: {name} {', '.join(found[name])}")
    if problems:
        return report
    # Imitation does not train the critic, so MAPPO starts it from its first random weights.
    report["criticIsUntrained"] = _same(fresh.critic.state_dict(), payload["critic"])
    for part in ("transformer", "actor"):
        if _same(getattr(fresh, part).state_dict(), payload[part]):
            problems.append(f"{part}: the weights are random, as if it was never trained")
    with tempfile.TemporaryDirectory() as folder:
        model_file = Path(folder) / "model.json"
        model_file.write_text(json.dumps(model.to_dict()), encoding="utf-8")
        config = TrainingConfig.from_dict(
            {
                "stage": "mappo",
                "experimentId": "checkpoint-check",
                "device": device,
                "initializationMode": "stage_init",
                "initCheckpoint": str(path),
                "allowRandomInit": False,
                "modelConfigPath": str(model_file),
                "maxUpdates": 1,
                "maxGames": games,
                "gamesPerUpdate": games,
                "parallelEnvironments": games,
                "maxDecisions": TRANSITIONS,
                "maxTransitionsPerGame": TRANSITIONS,
                "wallClockSeconds": 1800,
                "batchSize": 128,
                "ppoEpochs": 1,
                "checkpointDir": str(Path(folder) / "run"),
                "logDir": str(Path(folder) / "run" / "logs"),
            }
        )
        loaded, _agents, _payload = _load_stage_policy(config)
        for part in PARTS:
            if not _same(getattr(loaded, part).state_dict(), payload[part]):
                problems.append(f"{part}: the trainer did not load every weight of the file")
        # Illegal actions, wrong probabilities and nonfinite numbers all raise in here.
        result = run_mappo(config)
        trained = load_training_checkpoint(Path(folder) / "run" / "mappo.pt")
    report["update"] = {
        "completedGames": result["completed"],
        "truncatedGames": result["truncated"],
        **result["updates"][0],
    }
    if result["completed"] < games:
        problems.append(f"only {result['completed']} of {games} games came to an end")
    if not _same(trained["transformer"], payload["transformer"]):
        problems.append("the update changed the frozen encoder")
    for part in ("actor", "critic"):
        if _same(trained[part], payload[part]):
            problems.append(f"the update did not change the {part}")
        elif not all(torch.isfinite(value).all() for value in trained[part].values()):
            problems.append(f"the update made the {part} nonfinite")
    if _digest(path) != before:
        problems.append("the checkpoint file changed")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--games", type=int, default=2, help="complete games to train on")
    parser.add_argument("--output", type=Path, help="also write the report to this file")
    args = parser.parse_args(argv)
    report = check_checkpoint(args.checkpoint, args.device, args.games)
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
