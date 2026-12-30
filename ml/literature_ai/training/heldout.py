"""Final evaluation of a selected checkpoint on a held-out split.

    python -m literature_ai.training.heldout --checkpoint supervised.pt --dataset views \
        --output report.json --split test --confirm-final-test
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from literature_ai.contracts.errors import ContractError
from literature_ai.data.reader import ShardReader
from literature_ai.data.records import StreamedRecords, ViewIndex
from literature_ai.models.config import ModelConfig
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training.checkpoints import (
    check_actor_ownership_semantics,
    checkpoint_sha256,
    load_training_checkpoint,
    write_json_atomic,
)
from literature_ai.training.config import TrainingConfig
from literature_ai.training.imitation import evaluate_behavior_cloning
from literature_ai.training.observability import dataset_fingerprint
from literature_ai.training.production import ProductionConfig
from literature_ai.training.self_play import build_seat_agents
from literature_ai.training.supervised import evaluate_supervised

LIMITATIONS = (
    "The production corpus contains only rating-100 records, so these results say nothing "
    "about lower difficulty levels with weaker memory.",
    "Imitation accuracy measures agreement with the heuristic demonstrators, not gameplay "
    "strength.",
    "Projected known accuracy is deterministic constraint enforcement, not learned accuracy.",
    "The uniform feasible-owner baseline ignores request history; no symbolic baseline is "
    "available for training views.",
)


def load_policy(checkpoint: str | Path) -> tuple[TrainablePolicy, dict[str, Any]]:
    payload = load_training_checkpoint(checkpoint)
    model = ModelConfig.from_dict(payload["modelConfig"])
    agent = build_seat_agents(0, 100, model)["A1"]
    policy = TrainablePolicy(agent.transformer, agent.actor, agent.critic, model)
    policy.transformer.load_state_dict(payload["transformer"])
    policy.actor.load_state_dict(payload["actor"])
    policy.critic.load_state_dict(payload["critic"])
    policy.set_eval_mode()
    return policy, payload


def evaluate_heldout(
    checkpoint: str | Path,
    dataset: str | Path,
    split: str = "test",
    objective: str | None = None,
    device: str = "cpu",
    batch_size: int = 64,
    workers: int = 0,
    max_records: int | None = None,
    cache_dir: str | Path | None = None,
    precision: str = "fp32",
    confirm_final_test: bool = False,
) -> dict[str, Any]:
    if split not in ("validation", "test"):
        raise ContractError("held-out evaluation uses the validation or test split")
    if split == "test" and not confirm_final_test:
        raise ContractError("the test split is locked; pass --confirm-final-test after selection")
    policy, payload = load_policy(checkpoint)
    objective = objective or ("imitation" if payload.get("stage") == "imitation" else "ownership")
    if objective not in ("ownership", "imitation"):
        raise ContractError("objective must be ownership or imitation")
    if objective == "imitation":
        check_actor_ownership_semantics(payload)
    settings = ProductionConfig(precision=precision, validation_batch_size=batch_size)
    settings.validate()
    config = TrainingConfig(device=device, batch_size=batch_size, production=settings)
    config.validate()
    target = torch.device(device)
    policy.to(target)
    with ShardReader(workers) as reader:
        index = ViewIndex(dataset, reader, cache_dir=cache_dir)
        records = StreamedRecords(index, reader, split, objective)
        extras = payload.get("extras") or {}
        seen = extras.get("splitManifest") or extras.get("splitReport") or {}
        used = set(seen.get("trainGameIds") or [])
        if split == "test":
            used |= set(seen.get("validationGameIds") or [])
        if used & records.game_ids():
            raise ContractError("held-out games were used to train or select this checkpoint")
        records = records.limited(max_records, 0)
        before = {key: value.detach().clone() for key, value in policy.state_dict().items()}
        started = time.perf_counter()
        if objective == "ownership":
            metrics = evaluate_supervised(policy, records, config, target)
        else:
            metrics = evaluate_behavior_cloning(policy, records, target, config)
        seconds = time.perf_counter() - started
    if any(not torch.equal(before[key], value) for key, value in policy.state_dict().items()):
        raise ContractError("evaluation changed model parameters")
    return {
        "objective": objective,
        "split": split,
        "checkpoint": Path(checkpoint).name,
        "checkpointSha256": checkpoint_sha256(checkpoint),
        "datasetFingerprint": dataset_fingerprint(str(dataset)),
        "records": len(records),
        "seconds": seconds,
        "metrics": metrics,
        "limitations": list(LIMITATIONS),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on a held-out split")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", default="test", choices=["validation", "test"])
    parser.add_argument("--objective", choices=["ownership", "imitation"])
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--max-records", type=int)
    parser.add_argument("--validation-cache-dir")
    parser.add_argument("--precision", default="fp32")
    parser.add_argument("--confirm-final-test", action="store_true")
    args = parser.parse_args(argv)
    output = Path(args.output)
    if output.exists():
        raise ContractError(f"refusing to overwrite {output}")
    report = evaluate_heldout(
        args.checkpoint,
        args.dataset,
        args.split,
        args.objective,
        args.device,
        args.batch_size,
        args.workers,
        args.max_records,
        args.validation_cache_dir,
        args.precision,
        args.confirm_final_test,
    )
    write_json_atomic(output, report)
    print(json.dumps({key: report[key] for key in ("objective", "split", "records")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
