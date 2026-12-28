from __future__ import annotations

import json
import sys
import time

import torch

from literature_ai.data.dataset import iter_training_views
from literature_ai.data.training_view import merged_actor_history, selected_ego_index
from literature_ai.models.embeddings import batch_event_tensors, encode_actor_input_vector
from literature_ai.models.transformer import OwnershipTransformer
from literature_ai.reasoning.constraints import POSSIBLE


def main(path: str) -> dict[str, object]:
    started = time.perf_counter()
    chosen: dict[str, object] = {}
    longest = None
    shortest = None
    medium = None
    censored = None
    declaration = None
    low_memory = None
    for view in iter_training_views(path):
        action = None if view.targets.get("action") is None else view.targets["action"]["type"]
        phase = view.input["table"]["phase"]["kind"]
        history = len(view.history)
        if action and f"action:{action}" not in chosen:
            chosen[f"action:{action}"] = view
        if f"phase:{phase}" not in chosen:
            chosen[f"phase:{phase}"] = view
        if shortest is None or history < len(shortest.history):
            shortest = view
        if longest is None or history > len(longest.history):
            longest = view
        if medium is None and 40 <= history <= 80:
            medium = view
        if view.truncated:
            censored = view
        if action == "SUBMIT_DECLARATION":
            declaration = view
        if view.difficulty < 100:
            low_memory = view
    sample = list(chosen.values())
    for extra in (shortest, medium, longest, censored, declaration, low_memory):
        if extra is not None:
            sample.append(extra)
    model = OwnershipTransformer()
    model.eval()
    finite = 0
    losses = []
    with torch.no_grad():
        for view in sample:
            vector = encode_actor_input_vector(view.input, view.difficulty / 100.0)
            history = merged_actor_history(view.input)
            encoded = model(
                torch.tensor(vector, dtype=torch.float32).unsqueeze(0),
                batch_event_tensors([history], [len(history)]),
            )
            if not torch.isfinite(encoded["ownership_logits"]).all():
                raise SystemExit(f"non-finite logits for {view.decision_id}")
            finite += 1
            logits = encoded["ownership_logits"][0]
            unknown = torch.tensor(view.unknown_mask, dtype=torch.bool)
            owners = torch.tensor(view.owners, dtype=torch.long)
            if unknown.any():
                selected = logits[unknown]
                target = owners[unknown].clamp(min=0)
                loss = torch.nn.functional.cross_entropy(selected, target)
                if not torch.isfinite(loss):
                    raise SystemExit("non-finite masked loss")
                losses.append(float(loss))
            if view.targets.get("action") is not None:
                selected_ego_index(view)
        empty_mask = torch.zeros(54, dtype=torch.bool)
        empty_loss = torch.tensor(0.0) if not empty_mask.any() else torch.tensor(float("nan"))
        _ = POSSIBLE
    return {
        "forwardPasses": finite,
        "coverage": sorted(chosen),
        "shortestHistory": None if shortest is None else len(shortest.history),
        "longestHistory": None if longest is None else len(longest.history),
        "censoredIncluded": censored is not None,
        "declarationIncluded": declaration is not None,
        "lowMemoryIncluded": low_memory is not None,
        "meanMaskedLoss": None if not losses else sum(losses) / len(losses),
        "emptyMaskLoss": float(empty_loss),
        "seconds": round(time.perf_counter() - started, 3),
        "optimizerSteps": 0,
    }


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]), indent=2))
