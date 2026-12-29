from __future__ import annotations

import json
import sys
import time
from collections import Counter

from literature_ai.data.dataset import iter_training_views, validate_training_views
from literature_ai.data.training_view import selected_ego_index, value_target
from literature_ai.models.embeddings import encode_actor_input_vector


def validate(path: str) -> dict[str, object]:
    started = time.perf_counter()
    validate_training_views(path)
    counts: Counter[str] = Counter()
    splits: Counter[str] = Counter()
    policies: Counter[str] = Counter()
    phases: Counter[str] = Counter()
    actions: Counter[str] = Counter()
    difficulties: Counter[str] = Counter()
    games: set[str] = set()
    deals: dict[str, str] = {}
    max_history = 0
    for view in iter_training_views(path):
        counts["records"] += 1
        splits[view.split] += 1
        policies[str(view.metadata["policyId"])] += 1
        phases[str(view.input["table"]["phase"]["kind"])] += 1
        difficulties[str(view.difficulty)] += 1
        games.add(view.game_id)
        previous = deals.get(view.deal_group_id)
        if previous is not None and previous != view.split:
            raise SystemExit(f"deal group {view.deal_group_id} crosses splits")
        deals[view.deal_group_id] = view.split
        if view.metadata["eligibility"]["imitation"]:
            counts["imitation"] += 1
            if view.metadata["decisionSource"] == "random":
                raise SystemExit("random decision marked imitation-eligible")
        if view.metadata["eligibility"]["ownership"]:
            counts["ownership"] += 1
        if view.metadata["eligibility"]["value"]:
            counts["value"] += 1
            if view.outcome == "censored" or value_target(view.outcome) is None:
                raise SystemExit("censored outcome marked value-eligible")
        if view.targets.get("action") is not None:
            actions[str(view.targets["action"]["type"])] += 1
            selected_ego_index(view)
        encode_actor_input_vector(view.input, view.difficulty / 100.0)
        max_history = max(max_history, len(view.history))
        if view.metadata["disposition"] == "ACT":
            counts["playerActions"] += 1
        if view.split == "train":
            counts["train"] += 1
    elapsed = time.perf_counter() - started
    return {
        "records": counts["records"],
        "playerActions": counts["playerActions"],
        "train": counts["train"],
        "ownership": counts["ownership"],
        "imitation": counts["imitation"],
        "value": counts["value"],
        "games": len(games),
        "dealGroups": len(deals),
        "splits": dict(splits),
        "policies": dict(policies),
        "phases": dict(phases),
        "actions": dict(actions),
        "difficulties": dict(difficulties),
        "maxHistory": max_history,
        "seconds": round(elapsed, 3),
        "recordsPerSecond": round(counts["records"] / elapsed, 1) if elapsed else None,
    }


if __name__ == "__main__":
    print(json.dumps(validate(sys.argv[1]), indent=2))
