"""Plays a checkpoint, or a generator policy as a reference, against several opponents.

    python -m literature_ai.training.evaluation_runner --profile standard --device cuda \\
        --checkpoint imitation.pt --opponents random-legal heuristic-balanced

Every opponent gets the same deals, and both teams play every deal.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from literature_ai.training.evaluation import (
    evaluate_checkpoint,
    load_evaluation_profile,
    resolve_evaluation_mode,
)
from literature_ai.training.metrics import ExperimentLogger
from literature_ai.training.observability import (
    WANDB_MODES,
    ObservabilityConfig,
    environment_metadata,
)
from literature_ai.training.population import HEURISTIC_POLICIES, RANDOM_POLICY

GENERATOR_POLICIES = (RANDOM_POLICY, *HEURISTIC_POLICIES)


def _profile_for(profile: dict[str, Any], opponent: str | None) -> dict[str, Any]:
    if opponent is None:
        return profile
    if opponent == RANDOM_POLICY:
        return {**profile, "mode": "vs_random"}
    if opponent in HEURISTIC_POLICIES:
        return {**profile, "mode": "vs_heuristic", "opponentPolicy": opponent}
    return {**profile, "mode": "vs_historical", "historicalCheckpoint": opponent}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--profile", default="smoke", choices=["smoke", "standard", "extended"])
    evaluated = parser.add_mutually_exclusive_group()
    evaluated.add_argument("--checkpoint", help="without it, random weights are evaluated")
    evaluated.add_argument("--reference", choices=GENERATOR_POLICIES)
    parser.add_argument(
        "--opponents",
        nargs="+",
        metavar="OPPONENT",
        help=f"any of {', '.join(GENERATOR_POLICIES)}, or the path of a checkpoint",
    )
    parser.add_argument("--games", type=int, help="number of deals; both teams play each one")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--environments", type=int)
    parser.add_argument("--workers", type=int, help="engine processes")
    parser.add_argument("--output", default="runs/evaluation")
    parser.add_argument("--wandb", choices=WANDB_MODES, default="disabled")
    parser.add_argument("--wandb-project", default=ObservabilityConfig.project)
    parser.add_argument("--wandb-entity")
    parser.add_argument("--run-name")
    args = parser.parse_args(argv)
    profile = load_evaluation_profile(args.profile)
    for name, value in (
        ("maxGames", args.games),
        ("seed", args.seed),
        ("device", args.device),
        ("environments", args.environments),
        ("bridgeWorkers", args.workers),
        ("evaluatedPolicy", args.reference),
    ):
        if value is not None:
            profile[name] = value
    observability = ObservabilityConfig(
        wandb_mode=args.wandb,
        project=args.wandb_project,
        entity=args.wandb_entity,
        run_name=args.run_name,
    )
    observability.validate()
    summaries: dict[str, Any] = {}
    for number, opponent in enumerate(args.opponents or [None]):
        chosen = _profile_for(profile, opponent)
        # A single opponent keeps the plain layout.
        name = Path(opponent).stem if opponent and len(args.opponents) > 1 else ""
        if name in summaries:
            name = f"{name}-{number}"
        output = Path(args.output) / name
        metadata = {
            "stage": "evaluation",
            "evaluationProfile": args.profile,
            "evaluationMode": resolve_evaluation_mode(chosen),
            "resume.checkpoint": Path(args.checkpoint).name if args.checkpoint else None,
            **environment_metadata(torch.device(str(chosen.get("device", "cpu")))),
        }
        with ExperimentLogger(
            output / "logs",
            {"stage": "evaluation", "profile": chosen, "checkpoint": args.checkpoint},
            observability=observability,
            metadata=metadata,
        ) as logger:
            result = evaluate_checkpoint(args.checkpoint, chosen, output, logger)
        summaries[name] = result["summary"]
        print(json.dumps(result["summary"], indent=2), flush=True)
    if len(summaries) > 1:
        path = Path(args.output) / "summary.json"
        path.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
