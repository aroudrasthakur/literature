from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from literature_ai.contracts.errors import ContractError
from literature_ai.data.dataset import (
    _bundle_root_for,
    _child_path,
    _read_manifest,
    _require_view_schema,
    _validate_nested_provenance,
    _ViewValidationState,
    iter_training_views,
)
from literature_ai.data.training_view import selected_ego_index, value_target
from literature_ai.models.embeddings import encode_actor_input_vector


class _Summary:
    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()
        self.splits: Counter[str] = Counter()
        self.policies: Counter[str] = Counter()
        self.phases: Counter[str] = Counter()
        self.actions: Counter[str] = Counter()
        self.difficulties: Counter[str] = Counter()
        self.outcomes: Counter[str] = Counter()
        self.games: dict[str, str] = {}
        self.deals: dict[str, str] = {}
        self.max_history = 0

    def add(self, view) -> None:
        self.counts["records"] += 1
        self.splits[view.split] += 1
        self.policies[str(view.metadata["policyId"])] += 1
        self.phases[str(view.input["table"]["phase"]["kind"])] += 1
        self.difficulties[str(view.difficulty)] += 1
        self.outcomes[view.outcome] += 1
        self.games[view.game_id] = view.split
        previous = self.deals.get(view.deal_group_id)
        if previous is not None and previous != view.split:
            raise ContractError(f"deal group {view.deal_group_id} crosses splits")
        self.deals[view.deal_group_id] = view.split
        if view.metadata["disposition"] != "ACT":
            raise ContractError("exported training view is not an ACT decision")
        if view.metadata["informationRegime"] != "authorized":
            raise ContractError("exported training view is not authorized")
        if view.provenance != "natural":
            raise ContractError("exported training view is not a natural game")
        if view.metadata["eligibility"]["imitation"]:
            self.counts["imitation"] += 1
            if view.metadata["decisionSource"] == "random":
                raise ContractError("random decision marked imitation-eligible")
        if view.metadata["eligibility"]["ownership"]:
            self.counts["ownership"] += 1
        if view.metadata["eligibility"]["value"]:
            self.counts["value"] += 1
            if view.outcome == "censored" or value_target(view.outcome) is None:
                raise ContractError("censored outcome marked value-eligible")
        if view.truncated:
            self.counts["truncated"] += 1
        if view.targets.get("action") is not None:
            self.actions[str(view.targets["action"]["type"])] += 1
            selected_ego_index(view)
        encode_actor_input_vector(view.input, view.difficulty / 100.0)
        self.max_history = max(self.max_history, len(view.history))
        if view.metadata["disposition"] == "ACT":
            self.counts["playerActions"] += 1
        if view.split == "train":
            self.counts["train"] += 1

    def merge(self, other: _Summary) -> None:
        for name in (
            "counts",
            "splits",
            "policies",
            "phases",
            "actions",
            "difficulties",
            "outcomes",
        ):
            getattr(self, name).update(getattr(other, name))
        self.games.update(other.games)
        for deal, split in other.deals.items():
            previous = self.deals.get(deal)
            if previous is not None and previous != split:
                raise ContractError(f"deal group {deal} crosses splits")
            self.deals[deal] = split
        self.max_history = max(self.max_history, other.max_history)


def _scan(path: str, source: str | None = None) -> tuple[_ViewValidationState, _Summary]:
    state = _ViewValidationState()
    summary = _Summary()
    for view in iter_training_views(path, state, source=source):
        summary.add(view)
    return state, summary


def _leaves(directory: Path, bundle_root: Path, seen: set[Path]) -> list[Path]:
    resolved = directory.resolve()
    if resolved in seen:
        raise ContractError(f"cyclic or repeated manifest reference: {directory}")
    seen.add(resolved)
    manifest = _read_manifest(directory / "manifest.json")
    _require_view_schema(manifest)
    views = manifest.get("views")
    if views is not None and (not isinstance(views, int) or views < 0):
        raise ContractError("view manifest views must be a nonnegative integer")
    if manifest.get("split") not in (None, "train", "validation", "test", "all"):
        raise ContractError(f"invalid split {manifest.get('split')}")
    nested = manifest.get("blocks") or manifest.get("sources")
    if nested is None or "files" in manifest:
        return [resolved]
    if not isinstance(nested, list) or not nested:
        raise ContractError("view manifest lists no blocks")
    leaves: list[Path] = []
    for block in nested:
        if not isinstance(block, dict):
            raise ContractError("invalid block reference")
        child = _child_path(directory, block.get("name") or block.get("path"), "block", bundle_root)
        leaves.extend(_leaves(child, bundle_root, seen))
    return leaves


def _check_counts(directory: Path, bundle_root: Path, counts: dict[Path, int]) -> int:
    manifest = _read_manifest(directory / "manifest.json")
    nested = manifest.get("blocks") or manifest.get("sources")
    if nested is None or "files" in manifest:
        return counts[directory.resolve()]
    total = 0
    for block in nested:
        name = block.get("name") or block.get("path")
        written = _check_counts(
            _child_path(directory, name, "block", bundle_root), bundle_root, counts
        )
        expected = block.get("views")
        if expected is not None and expected != written:
            raise ContractError(f"{name}: record count differs")
        total += written
    declared = manifest.get("views")
    if declared is not None and declared != total:
        raise ContractError("aggregate record count differs")
    return total


def _merge_state(target: _ViewValidationState, other: _ViewValidationState) -> None:
    duplicate = target.decisions.intersection(other.decisions)
    if duplicate:
        raise ContractError(f"duplicate decision {next(iter(duplicate))}")
    target.decisions.update(other.decisions)
    for game_id, value in other.games.items():
        if game_id in target.games:
            raise ContractError(f"duplicate game {game_id} across blocks")
        target.games[game_id] = value
        target.game_deals[game_id] = other.game_deals[game_id]
    for deal, split in other.deals.items():
        previous = target.deals.get(deal)
        if previous is not None and previous != split:
            raise ContractError(f"deal group {deal} crosses splits")
        target.deals[deal] = split
    target.records += other.records


def validate(path: str, workers: int = 1) -> dict[str, object]:
    started = time.perf_counter()
    root = Path(path)
    leaves: list[Path] = []
    bundle_root = root
    if workers > 1 and root.is_dir():
        manifest = _read_manifest(root / "manifest.json")
        bundle_root = _bundle_root_for(root, manifest.get("blocks") or manifest.get("sources"))
        leaves = _leaves(root, bundle_root, set())
    if len(leaves) > 1:
        state = _ViewValidationState()
        state.bundle_root = bundle_root
        summary = _Summary()
        counts: dict[Path, int] = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_scan, str(leaf), str(leaf)): leaf for leaf in leaves}
            for done, future in enumerate(as_completed(futures), start=1):
                leaf_state, leaf_summary = future.result()
                counts[futures[future]] = leaf_state.records
                _merge_state(state, leaf_state)
                summary.merge(leaf_summary)
                elapsed = time.perf_counter() - started
                eta = elapsed / done * (len(leaves) - done)
                print(
                    f"validated blocks {done}/{len(leaves)} ({done * 100 // len(leaves)}%) "
                    f"elapsed={elapsed:.0f}s rate={state.records / elapsed:.0f}/s eta={eta:.0f}s",
                    file=sys.stderr,
                    flush=True,
                )
        _check_counts(root, bundle_root, counts)
    else:
        state, summary = _scan(path)
    if root.is_dir():
        _validate_nested_provenance(root, state)
    elapsed = time.perf_counter() - started
    counts_ = summary.counts
    return {
        "records": counts_["records"],
        "playerActions": counts_["playerActions"],
        "train": counts_["train"],
        "ownership": counts_["ownership"],
        "imitation": counts_["imitation"],
        "value": counts_["value"],
        "truncatedRecords": counts_["truncated"],
        "games": len(summary.games),
        "dealGroups": len(summary.deals),
        "splits": dict(summary.splits),
        "gamesBySplit": dict(Counter(summary.games.values())),
        "dealGroupsBySplit": dict(Counter(summary.deals.values())),
        "outcomes": dict(summary.outcomes),
        "policies": dict(summary.policies),
        "phases": dict(summary.phases),
        "actions": dict(summary.actions),
        "difficulties": dict(summary.difficulties),
        "maxHistory": summary.max_history,
        "seconds": round(elapsed, 3),
        "recordsPerSecond": round(counts_["records"] / elapsed, 1) if elapsed else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate every exported training view.")
    parser.add_argument("path")
    parser.add_argument("--workers", type=int, default=1)
    arguments = parser.parse_args()
    print(json.dumps(validate(arguments.path, arguments.workers), indent=2))
