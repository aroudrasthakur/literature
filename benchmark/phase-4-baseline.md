# Phase 4 baseline benchmark

Date: 2026-12-27  
Branch: `feat/training-data`  
Base commit: `348dcfcf02c14cd78cc1e9e9986ec42ea2bf9d42`  
Working tree: Phase 4 repairs from stage 5.0, uncommitted

This document records the repaired Phase 4 simulator after the stage 5.0 correctness work. The owner conditionally approved it for rating-100 tactical scenario development. Frozen copies of the evaluation reports and sweeps are in [phase-4-repaired/](phase-4-repaired/). It is not a Phase 5 tactical result. Higher memory rating is not treated as evidence of stronger play. Victories against `random-legal` are not evidence of optimal or human-level play.

## Machine and versions

- Node 24.11.1
- CPU: 13th Gen Intel Core i7-1360P, 16 logical processors
- Ruleset: `literature-6p-v1.1` version `1.2`
- Generator: `0.4.1`
- Dataset schema: `literature-dataset/2`
- Streams: `literature-rng/v1`
- Memory: `symbolic-v1.1`
- Belief provider: `symbolic/1.1`
- Engine source hash: `56425cd8bf9797d1a18f2d211666e8ad1c6205e7c2eade196d6e42bda907502f`
- Generator source hash: `62c9371f45c2914dd3cdee3fcca2c8c576e0d6a6c535b7965eda22241a2dba08`

The public test seed was used. It is not repeated here.

## Check results

| Command                                                               | Result                                                    | Recorded time                                 |
| --------------------------------------------------------------------- | --------------------------------------------------------- | --------------------------------------------- |
| `npm run typecheck -w @literature/simulator`                          | Passed                                                    | 6.6 s, with dataset-eval typecheck            |
| `npm run typecheck -w @literature/dataset-evals`                      | Passed                                                    | Included above                                |
| `npm run test:simulator`                                              | Passed. Simulator 117 tests, dataset evals 15 tests       | Simulator 102.0 s, dataset evals 43.0 s       |
| `npm run eval:dataset -- --profile smoke`                             | Passed                                                    | 275.8 s                                       |
| `npm run eval:dataset -- --profile standard`                          | Passed                                                    | 1475.1 s                                      |
| Rating-100 golden comparison, 100 games                               | 0 action or outcome mismatches against unrepaired Phase 4 | About 2 minutes, including the prior ablation |
| Rating-100 golden comparison, 440 games                               | 0 mismatches against unrepaired Phase 4                   | 1517.3 s                                      |
| Rating-100 comparison with Phase 3 golden, memory stripped from turns | 440 of 440 match                                          | 429.5 s                                       |

Smoke batches at the default rating of 100:

- Natural: 100 games, 0 truncated, median 131 transitions
- Random: 100 games, 0 truncated
- Restless: 20 games, 20 truncated by design

Smoke strength against `random-legal`, 20 deals each, rating 100:

| Policy               | Win rate | Interval       |
| -------------------- | -------- | -------------- |
| `heuristic-basic`    | 0.975    | 0.800 to 0.997 |
| `heuristic-cautious` | 1.000    | 0.839 to 1.000 |
| `heuristic-bold`     | 0.900    | 0.699 to 0.972 |
| `heuristic-balanced` | 1.000    | 0.839 to 1.000 |

These intervals are wide. They show that each heuristic beat random play at rating 100. They do not rank the heuristics against each other.

## Dataset evaluation standard

Profile time: 1475.1 s. Result: passed. Workers: 8.

- Natural: 1000 games, 0 truncated, median 134 transitions, wins A 502 / B 498
- Random: 1000 games, 0 truncated, median 244 transitions
- Restless: 50 games, 50 truncated by design

Strength, 300 deals each, rating 100:

| Comparison                                   | Win rate | Interval         |
| -------------------------------------------- | -------- | ---------------- |
| `heuristic-basic` vs `random-legal`          | 0.9967   | 0.9814 to 0.9994 |
| `heuristic-cautious` vs `random-legal`       | 1.0000   | 0.9874 to 1.0000 |
| `heuristic-bold` vs `random-legal`           | 0.9133   | 0.8760 to 0.9402 |
| `heuristic-balanced` vs `random-legal`       | 1.0000   | 0.9874 to 1.0000 |
| `heuristic-balanced` vs `heuristic-basic`    | 0.9850   | 0.9639 to 0.9938 |
| `heuristic-balanced` vs `heuristic-bold`     | 0.6150   | 0.5588 to 0.6683 |
| `heuristic-balanced` vs `heuristic-cautious` | 0.5383   | 0.4818 to 0.5939 |

The balanced-versus-cautious interval includes one half. That comparison does not show a clear ranking. These figures are rating-100 policy results. They are not a memory-rating ranking.

A separate 1-worker versus 8-worker generation corpus was not regenerated after the repair. The standard profile did check that 1 worker and many workers write the same bytes.

## Rating sweep

Three games were played for each of 5 policies and 14 ratings: 0, 10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90, 99 and 100. The unrepaired tree is commit `348dcfc`. The repaired tree is the stage 5.0 working tree.

| Measure                | Before repair            | After repair               |
| ---------------------- | ------------------------ | -------------------------- |
| Games                  | 210                      | 210                        |
| Crashes                | 45                       | 0                          |
| Finished               | 88                       | 162                        |
| Truncated              | 77                       | 48                         |
| True owner at chance 0 | present below rating 100 | 0 of 2,702,826 card checks |
| Wrong hard owner       | present below rating 100 | 0 of 2,702,826 card checks |

Crash messages before repair were `A card has no remaining candidate` and `A live card has no allowed seat`. After repair, every finished or truncated game replayed.

Truncation remains common below rating 100, especially for `heuristic-basic`. The 800-transition limit was not changed. Truncated games are not counted as losses.

Mean retained snapshot size rose with rating, as capacity requires. Rating 100 stores the complete authorized history. Retention is a memory measurement, not a strength measurement.

Same-policy tables do not measure whether a higher rating plays better. Team win counts in the sweep are not a difficulty ranking.

## Difficulty assignment

Before repair, `per_seat` and `per_team` gave every seat the same rating, and `teamRatings` was ignored, leaving every seat at 100.

After repair, eight `per_seat` games drew both 0 and 100 across seats. Eight `per_team` games gave each team one rating, 20 or 80. Eight `teamRatings: [0, 50]` games kept those ratings on the two teams and swapped them with the sides.

A later mixed-difficulty probe played 16 games, four policies against `random-legal`, with team ratings 0 and 100. All 16 finished. Belief checks on 2,747 decisions found 0 true owners at chance 0 and 0 wrong hard owners. Policy observations contained no `gameId`, `revision` or `phaseId`.

## Memory capacity and retention

Capacity is unchanged from the approved Phase 4 formula:

| Rating | Capacity  |
| ------ | --------- |
| 0      | 8         |
| 10     | 11        |
| 20     | 14        |
| 25     | 16        |
| 30     | 18        |
| 40     | 24        |
| 50     | 32        |
| 60     | 42        |
| 70     | 56        |
| 75     | 64        |
| 80     | 85        |
| 90     | 152       |
| 99     | 256       |
| 100    | unlimited |

Mean retained public entries in the repaired `random-legal` sweep rose from 7.5 at rating 0 to 113.3 at rating 99. Rating 100 keeps the complete authorized history, so the sweep recorded no partial snapshot size there. Capacity hits were common at low ratings and rare near rating 99. Retention describes memory, not playing strength.

## Performance

The slowdown below rating 100 is caused by memory recording and eviction, not by belief reconstruction. `random-legal` does not call `deduce`. Before the memory-pass optimization, one `random-legal` game took about 0.30 s at rating 100 and about 6.8 s at rating 99. Replaying one seat's memory updates took 5.7 ms at rating 100 and 1,426 ms at rating 99.

The forgetting pass was recomputing set control, claim value and reinforcement from the full retained list for every entry. The pass now computes each set's control once and reuses grouped retained entries. The cached hazard matched the uncached hazard on every checked entry. No belief cache was added.

After that change, one profiled game took:

| Rating | `random-legal` play | `heuristic-balanced` play | Belief reconstruction |
| ------ | ------------------- | ------------------------- | --------------------- |
| 0      | 474 ms              | 1,473 ms                  | 340 ms                |
| 50     | 548 ms              | 1,514 ms                  | 202 ms                |
| 99     | 2,087 ms            | 2,127 ms                  | 88 ms                 |
| 100    | 324 ms              | 394 ms                    | 67 ms                 |

Engine transitions, observation projection, replay validation and serialization stayed well below the play time. Rating 99 is still slower than rating 100 because capacity is 256 and every request still scores the retained entries. That remaining gap is a performance limit, not a correctness failure.

In the repaired three-game sweep, `random-legal` took about 3.2 s per game at rating 99 and 0.34 s at rating 100.

## Initial-hand prior

The experimental prior was left in place. On three `heuristic-balanced` games, ownership log loss with and without the prior was:

| Rating | With prior | Without prior |
| ------ | ---------- | ------------- |
| 0      | 1.0925     | 1.0925        |
| 50     | 0.8651     | 0.8651        |
| 80     | 0.9780     | 0.9781        |
| 100    | 0.9195     | 0.9195        |

The measured difference is negligible. Removing the prior is an approval decision, not a silent change.

## What this baseline does not show

- It does not show that a higher memory rating produces stronger play.
- The sweep uses three games per cell. Truncation and win counts are descriptive.
- `DATASET_CONTRACT.md` still requires schema version 1. Production generation remains blocked.
- Lower-rating truncation and difficulty-strength calibration remain outstanding. They do not block rating-100 tactical development.
- No tactical scenario, sampler or counterfactual evaluation was run in this baseline.
