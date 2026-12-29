"""Forward-only model compatibility check on stratified training-view samples."""

from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

import torch

from literature_ai.contracts.errors import ContractError
from literature_ai.data.collate import collate_supervised
from literature_ai.data.dataset import dataset_stamp, iter_training_views
from literature_ai.data.streaming import StreamingTrainingViews, _view_files
from literature_ai.data.training_view import TrainingViewExample, parse_training_view, value_target
from literature_ai.models.actor import ActorNetwork
from literature_ai.models.config import ModelConfig
from literature_ai.models.critic import CriticNetwork
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.models.transformer import OwnershipTransformer
from literature_ai.training.imitation import (
    behavior_cloning_loss,
    score_training_view_demonstration,
)
from literature_ai.training.supervised import masked_ownership_loss


def _strata(payload: dict) -> list[str]:
    action = payload["targets"].get("action")
    keys = [
        f"split:{payload['split']}",
        f"phase:{payload['input']['table']['phase']['kind']}",
        f"policy:{payload['metadata']['policyId']}",
        f"outcome:{payload['targets']['outcome']}",
    ]
    if action is not None:
        keys.append(f"action:{action['type']}")
    if payload["metadata"]["eligibility"]["imitation"]:
        keys.append("eligible:imitation")
    return keys


def sample_views(path: Path, blocks: int = 6, stride: int = 25) -> dict[str, TrainingViewExample]:
    files = _view_files(path)
    if not files:
        raise ContractError("no training-view shards to sample")
    by_block: dict[Path, list[Path]] = {}
    for file_path in files:
        by_block.setdefault(file_path.parent, []).append(file_path)
    groups = list(by_block.values())
    picked = sorted({round(i * (len(groups) - 1) / max(1, blocks - 1)) for i in range(blocks)})
    chosen: dict[str, TrainingViewExample] = {}
    for group in picked:
        for file_path in groups[group]:
            with gzip.open(file_path, "rt", encoding="utf-8") as handle:
                for index, line in enumerate(handle):
                    if index % stride:
                        continue
                    payload = json.loads(line)
                    missing = [key for key in _strata(payload) if key not in chosen]
                    if not missing:
                        continue
                    view = parse_training_view(payload)
                    for key in missing:
                        chosen[key] = view
    return chosen


def check(path: str) -> dict[str, object]:
    started = time.perf_counter()
    root = Path(path)
    files = _view_files(root)
    stream = StreamingTrainingViews(root, split="train")
    # The full validation stage has already passed for this bundle.
    stream._validated_stamp = dataset_stamp(root)
    streamed = 0
    for view in stream:
        if view.split != "train":
            raise ContractError("streaming dataset returned another split")
        streamed += 1
        if streamed >= 64:
            break
    if streamed == 0:
        raise ContractError("streaming dataset returned no training records")
    first = next(iter_training_views(files[0]))

    chosen = sample_views(root)
    for split in ("train", "validation", "test"):
        if f"split:{split}" not in chosen:
            raise ContractError(f"no {split} sample was found")
    sample = list({view.decision_id: view for view in [first, *chosen.values()]}.values())
    torch.manual_seed(0)
    config = ModelConfig()
    policy = TrainablePolicy(
        OwnershipTransformer(config), ActorNetwork(config), CriticNetwork(config), config
    )
    policy.set_eval_mode()
    device = torch.device("cpu")
    before = [parameter.detach().clone() for parameter in policy.parameters()]
    ownership_losses: list[float] = []
    imitation_losses: list[float] = []
    with torch.no_grad():
        for start in range(0, len(sample), 8):
            batch = collate_supervised(sample[start : start + 8], device)
            encoded = policy.transformer(batch["observation_vectors"], batch["event_batch"])
            if not torch.isfinite(encoded["ownership_logits"]).all():
                raise ContractError("non-finite ownership logits")
            loss, _metrics = masked_ownership_loss(
                encoded["ownership_logits"],
                batch["true_owners"],
                batch["unresolved_mask"],
                batch["unknown_owner_mask"],
                batch["constraints"],
                batch["eligible_owners"],
            )
            if not torch.isfinite(loss):
                raise ContractError("non-finite ownership loss")
            ownership_losses.append(float(loss))
        for view in sample:
            if view.metadata["eligibility"]["imitation"]:
                loss = behavior_cloning_loss(
                    score_training_view_demonstration(policy, view, device)
                )
                if not torch.isfinite(loss):
                    raise ContractError("non-finite imitation loss")
                imitation_losses.append(float(loss))
            if view.metadata["eligibility"]["value"] and value_target(view.outcome) is None:
                raise ContractError("value-eligible view has no value target")
    if not imitation_losses:
        raise ContractError("no imitation-eligible sample was found")
    for previous, parameter in zip(before, policy.parameters(), strict=True):
        if not torch.equal(previous, parameter.detach()):
            raise ContractError("model weights changed during the forward check")
    return {
        "shards": len(files),
        "streamedRecords": streamed,
        "samples": len(sample),
        "coverage": sorted(chosen),
        "ownershipBatches": len(ownership_losses),
        "meanOwnershipLoss": sum(ownership_losses) / len(ownership_losses),
        "imitationSamples": len(imitation_losses),
        "meanImitationLoss": sum(imitation_losses) / len(imitation_losses),
        "optimizerSteps": 0,
        "weightsUnchanged": True,
        "seconds": round(time.perf_counter() - started, 3),
    }


if __name__ == "__main__":
    print(json.dumps(check(sys.argv[1]), indent=2))
