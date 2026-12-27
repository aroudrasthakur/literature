from __future__ import annotations

import argparse
import json

from literature_ai.training.evaluation import evaluate_checkpoint, load_evaluation_profile


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Literature AI evaluation runner")
    parser.add_argument("--profile", default="smoke", choices=["smoke", "standard", "extended"])
    parser.add_argument("--checkpoint")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", default="runs/evaluation")
    args = parser.parse_args(argv)
    profile = load_evaluation_profile(args.profile)
    if args.seed is not None:
        profile["seed"] = args.seed
    result = evaluate_checkpoint(args.checkpoint, profile, args.output)
    print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
