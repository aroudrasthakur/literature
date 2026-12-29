from __future__ import annotations

import argparse
import json
from pathlib import Path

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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Literature AI evaluation runner")
    parser.add_argument("--profile", default="smoke", choices=["smoke", "standard", "extended"])
    parser.add_argument("--checkpoint")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", default="runs/evaluation")
    parser.add_argument("--wandb", choices=WANDB_MODES, default="disabled")
    parser.add_argument("--wandb-project", default=ObservabilityConfig.project)
    parser.add_argument("--wandb-entity")
    parser.add_argument("--run-name")
    args = parser.parse_args(argv)
    profile = load_evaluation_profile(args.profile)
    if args.seed is not None:
        profile["seed"] = args.seed
    observability = ObservabilityConfig(
        wandb_mode=args.wandb,
        project=args.wandb_project,
        entity=args.wandb_entity,
        run_name=args.run_name,
    )
    observability.validate()
    metadata = {
        "stage": "evaluation",
        "evaluationProfile": args.profile,
        "evaluationMode": resolve_evaluation_mode(profile),
        "resume.checkpoint": Path(args.checkpoint).name if args.checkpoint else None,
        **environment_metadata(torch.device("cpu")),
    }
    with ExperimentLogger(
        Path(args.output) / "logs",
        {"stage": "evaluation", "profile": profile, "checkpoint": args.checkpoint},
        observability=observability,
        metadata=metadata,
    ) as logger:
        result = evaluate_checkpoint(args.checkpoint, profile, args.output, logger)
    print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
