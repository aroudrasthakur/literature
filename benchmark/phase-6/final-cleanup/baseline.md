# Phase 6 final cleanup baseline

- Branch `main`, commit `20e712b`, clean working tree at start.
- Generator `0.5.0`. Training view `literature-training-view/3`. Canonical schema `literature-dataset/2`.
- Phase 6 rating-100 pilot remains the last measured corpus: 1,000 finished games, 0 truncated, 153,568 player-action records, 96,344 imitation-eligible records.
- Production 2-million-record generation was not executed. No model was trained.

## Confirmed remaining gaps

1. Corpus generation accepts only a game count. The 13,024-game recommendation does not guarantee 2 million player-action records.
2. Split isolation checks deal groups and rotational fingerprints inside one dataset directory. Team-swapped deals, cross-block ranges, cross-shard exports and multiple corpus directories are not checked together.
3. Imitation eligibility admits every authorized ACT from balanced, cautious and bold policies. Forced single-legal-action decisions, unknown policy versions and conflicting metadata are not rejected.
4. Recovery tests cover resume, leftover temporary blocks, concurrent locks and version mismatch. Several interruption and integrity faults listed for this cleanup are untested.
5. Peak process memory was not instrumented. Standard dataset evaluation was not rerun on the Phase 6 implementation.
6. Documentation still describes game-count production commands and, in one place, the old live Python observation path.
