# Phase 6 execution log

## 2026-12-28 baseline

- Branch `main`, commit `8a2a4d83b9692aa2c78b0cbf532ec22f8ec5b323`, clean at start.
- Node 24.11.1. Python 3.12.3 in `ml/.venv`.
- Machine: about 15.7 GiB RAM, about 3.3 GiB free at start, about 89 GB disk free.
- Generated data written to `C:\Users\aroud\literature-phase6-data`, outside the repository and OneDrive.
- Python tests: 166 passed. The earlier report of 168 is not reproduced.
- Engine: 218 passed.
- Backend: first `npm test` failed two Convex tests with `RATE_LIMITED`. Immediate rerun passed 36/36. Convex is out of scope and was not changed.
- Simulator: 209 passed. Dataset evals: 15 passed.
- Decision: keep the seven `literature-dataset/2` tables. Training views become `/3`.
- Decision: generate independent game blocks with stable global indices.
- Decision: do not push CI changes.

## Implementation

- Generator version `0.5.0`. Training view `literature-training-view/3`. Feature schema 2.
- TypeScript remains the only memory and actor-projection implementation.
- Live bridge, rollouts and inference can consume `ActorInput`.
- Production corpora write independent verified blocks, resume, and reject incompatible versions.
- Python streams JSONL, gzip parts and corpus view directories. Stored splits are authoritative.
- J6 encoded authorized pacing and history extras. Metadata stays outside actor features.
- J3 pacing modes exist only for experiments. Production policies keep `unknownPacing=hold`. No policy version bump.

## Probes and experiments

- Worker benchmark on 8 games: 1 worker 5.13 s, 2 workers 2.74 s, 4 workers 2.73 s. Production path uses 2 workers.
- 10-game probe: 10 finished, 1,538 views, Python validation passed.
- 100-game probe: 100 finished, 0 truncated, 14,946 views, Python validation passed.
- Pacing screen: floor and lower-bound did not clear mixed-difficulty truncation. Rating-100 games stayed identical across modes.
- Mixed-difficulty screen, 24 games each: rating 0 truncated 16, rating 25 truncated 7, rating 50 truncated 4, rating 75 truncated 2. Mixed difficulty is not production-ready.
- Rating-100 1,600-transition sensitivity: 20/20 finished, max 375 transitions. Default remains 800.
- Post-change dataset smoke evaluation passed in 413.1 s. Extended tactical workload not run.

## Pilot

- Seed `4eb31ac7fb98b3bf2ce65392653d713ac69d68aefeb028d062be1f309d294a4b`.
- 1,000 attempted, 1,000 finished, 0 truncated, 0 failed.
- Resume regenerated `block-00003` with matching manifest and games bytes.
- Verification after resume: 1,000 games, 0 failures, 147.38 s.
- Exported 153,568 player-action records. Python validated every block.
- Diagnostics: 1,000 unique games, 1,000 deal groups, 0 duplicates, lengths 65/136/486.
- Observable detectors ran on all 1,000 pilot games and 155,558 decisions.
- Stratified forward passes used initialized weights and no optimizer steps.
- Two DataLoader workers on all 16 exported view files read 153,568 records, all unique.

## Final regression

- Python suite passed, 174 tests.
- Simulator: 219 passed.
- Engine: 218 passed.
- Dataset eval unit tests: 15 passed.

## Assumptions

- A block is an ordinary `/2` dataset directory covering a fixed game-index range.
- View metadata stays outside `input`.
- Rating-100 core generation is validated even though mixed difficulty failed.
- Extended tactical counterfactual annotation is deferred (J7).
- Initial-hand cards remain encoded through `ownHand`; history also carries the `initial_hand` event type.
- Natural generation assigns one deal group per game index. Related rotations and team swaps were absent from this pilot.
- The production 2-million-record command was not executed.
