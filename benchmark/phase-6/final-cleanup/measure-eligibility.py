"""Count forced and imitation-eligible records in an existing view export."""

from __future__ import annotations

import gzip
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "ml"))

from literature_ai.data.training_view import count_ego_legal_actions


def iter_raw(path: Path):
    if path.is_file():
        opener = gzip.open if path.name.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)
        return
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if "blocks" in manifest:
        for block in manifest["blocks"]:
            yield from iter_raw(path / block["name"])
        return
    for entry in manifest.get("files", []):
        yield from iter_raw(path / entry["path"])


def main() -> None:
    path = Path(sys.argv[1])
    counts: Counter[str] = Counter()
    for view in iter_raw(path):
        counts["records"] += 1
        legal = count_ego_legal_actions(view["input"]["legalActions"])
        if legal <= 1:
            counts["forced"] += 1
        policy = str(view["metadata"]["policyId"])
        approved = policy.startswith(
            ("heuristic-balanced/1/", "heuristic-cautious/1/", "heuristic-bold/1/")
        )
        previous = (
            approved
            and view["metadata"]["decisionSource"] == "policy"
            and view["metadata"]["disposition"] == "ACT"
            and view["targets"].get("action") is not None
        )
        if previous:
            counts["previousImitation"] += 1
            if legal <= 1:
                counts["forcedPreviousImitation"] += 1
        current = previous and legal > 1
        if current:
            counts["imitation"] += 1
        if view["metadata"]["eligibility"]["ownership"]:
            counts["ownership"] += 1
        if view["metadata"]["eligibility"]["value"]:
            counts["value"] += 1
    records = counts["records"] or 1
    previous_count = counts["previousImitation"] or 1
    report = {
        **counts,
        "forcedShare": round(counts["forced"] / records, 4),
        "forcedShareOfPreviousImitation": round(
            counts["forcedPreviousImitation"] / previous_count, 4
        ),
        "expectedImitationInTwoMillion": round(
            2_000_000 * (counts["imitation"] / records)
        ),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
