# Phase 3 baseline benchmark

Date: 2026-12-27  
Branch: `feat/training-data`  
Commit: `8a536891099998c15d2e74214c8b3b5604452123`  
Working tree at the start of the baseline: clean

This document records the Phase 3 simulator, dataset, and runtime baseline. It was measured before any Phase 4 memory code. It is not a Phase 4 result.

## Machine and versions

- Node 24.11.1, npm 11.6.2
- CPU: 13th Gen Intel Core i7-1360P, 16 logical processors
- Ruleset: `literature-6p-v1.1` version `1.2`
- Generator: `0.3.0`
- Dataset schema: `literature-dataset/1`
- Streams: `literature-rng/v1`
- Engine commit recorded by the evaluator: `a6da344ac60e5e05525c37f8c1371401c8cb6c2e`
- Engine source hash: `56425cd8bf9797d1a18f2d211666e8ad1c6205e7c2eade196d6e42bda907502f`
- Generator source hash: `989ad189cb90c97a23a9359c4b1740496744aecf270737466e4e728eef54d828`

Benchmark games used corpus `phase4-baseline` and the public dataset-eval test seed. The seed is not repeated here. Generation logs written by npm may still contain the command line.

## Check results

| Command                                          | Result                                             | Recorded time                          |
| ------------------------------------------------ | -------------------------------------------------- | -------------------------------------- |
| `npm test`                                       | Passed. Engine 218 tests, backend 36 tests         | Engine 4.44 s, backend 15.61 s         |
| `npm run test:extended`                          | Passed, 1 test                                     | 138.91 s                               |
| `npm run test:simulator`                         | Passed. Simulator 83 tests, dataset evals 15 tests | Simulator 80.0 s, dataset evals 47.8 s |
| `npm run typecheck`                              | Passed                                             | Not separately timed                   |
| `npm run lint`                                   | Passed                                             | Not separately timed                   |
| `npm run format:check`                           | Failed                                             | Not separately timed                   |
| `npx prettier --check . --end-of-line auto`      | Passed                                             | Not separately timed                   |
| `npm run build`                                  | Passed                                             | Vite build 2.93 s                      |
| `npm run eval:game-engine -- --profile smoke`    | Passed, 1239/1239, 100/100 simulations finished    | 5.751 s                                |
| `npm run eval:game-engine -- --profile standard` | Passed, 2142/2142, 1000/1000 simulations finished  | 33.148 s                               |
| `npm run eval:dataset -- --profile smoke`        | Passed                                             | 144.2 s                                |
| `npm run eval:dataset -- --profile standard`     | Passed                                             | 1697.4 s                               |

`format:check` failed because this Windows checkout uses CRLF line endings. The same check with `--end-of-line auto` passed. That is an existing local failure, not a Phase 3 logic failure.

Both dataset profiles left these checks as not run, which is correct for Phase 3:

- Memory behaviour
- Scenario reachability and estimates

The first background attempts at the unit, type, lint, and build checks, and at the `random-legal` / `heuristic-basic` benchmarks, were aborted. The figures in this document come from the later completed runs.

## Dataset evaluation smoke

Profile time: 144.2 s. Result: passed.

| Check                                | Time   |
| ------------------------------------ | ------ |
| Stream test vectors                  | 0 s    |
| Shuffle uniformity                   | 6.1 s  |
| Stream independence                  | 0.2 s  |
| Generation, replay and table rebuild | 40.4 s |
| Truncation by policy                 | 0 s    |
| Phase and transition coverage        | 3.9 s  |
| Dispositions and expiry causes       | 0 s    |
| Same bytes with 1 and many workers   | 10.2 s |
| Policy input isolation               | 3.7 s  |
| Schema validation and unknown fields | 0.1 s  |
| Actor loader isolation               | 9 s    |
| Planted leaks                        | 29.2 s |
| Split isolation                      | 1.3 s  |
| Timing independence                  | 23 s   |
| Policy strength                      | 13.5 s |

Batches:

- Natural: 100 games, 0 truncated
- Random: 100 games, 0 truncated
- Restless: 20 games, 20 truncated. This batch is coverage, and the 1% truncation limit does not apply to it.

Strength against `random-legal`, 20 deals each:

| Policy               | Win rate | Interval       |
| -------------------- | -------- | -------------- |
| `heuristic-basic`    | 0.975    | 0.800 to 0.997 |
| `heuristic-cautious` | 1        | 0.839 to 1     |
| `heuristic-bold`     | 0.900    | 0.699 to 0.972 |
| `heuristic-balanced` | 1        | 0.839 to 1     |

## Dataset evaluation standard

Profile time: 1697.4 s. Result: passed.

| Check                                | Time    |
| ------------------------------------ | ------- |
| Stream test vectors                  | 0 s     |
| Shuffle uniformity                   | 2.2 s   |
| Stream independence                  | 0.1 s   |
| Generation, replay and table rebuild | 288.1 s |
| Truncation by policy                 | 0 s     |
| Phase and transition coverage        | 30.9 s  |
| Dispositions and expiry causes       | 0 s     |
| Same bytes with 1 and many workers   | 356.8 s |
| Policy input isolation               | 99.5 s  |
| Schema validation and unknown fields | 0.3 s   |
| Actor loader isolation               | 349.3 s |
| Planted leaks                        | 41.2 s  |
| Split isolation                      | 1.7 s   |
| Timing independence                  | 246.4 s |
| Policy strength                      | 269 s   |

Batches:

- Natural: 1000 games, 0 truncated, median 134 transitions
- Random: 1000 games, 0 truncated, median 244 transitions
- Restless: 50 games, 50 truncated at the 800-transition limit

Strength, 300 deals each, no truncated games:

| Comparison                                        | Win rate | Interval         | Mean set difference |
| ------------------------------------------------- | -------- | ---------------- | ------------------- |
| `heuristic-basic` against `random-legal`          | 0.9967   | 0.9814 to 0.9994 | 4.603               |
| `heuristic-cautious` against `random-legal`       | 1        | 0.9874 to 1      | 4.868               |
| `heuristic-bold` against `random-legal`           | 0.9133   | 0.8760 to 0.9402 | 2.387               |
| `heuristic-balanced` against `random-legal`       | 1        | 0.9874 to 1      | 4.845               |
| `heuristic-balanced` against `heuristic-basic`    | 0.985    | 0.9639 to 0.9938 | 4.285               |
| `heuristic-balanced` against `heuristic-bold`     | 0.615    | 0.5588 to 0.6683 | 0.588               |
| `heuristic-balanced` against `heuristic-cautious` | 0.5383   | 0.4818 to 0.5939 | 0.188               |

## Generation benchmarks

Each row is one run of 400 games. These are not medians of three runs. Every dataset replayed with 400 verified games, no failures, and matching engine state. Worker count did not change the recorded game counts, decisions, or on-disk size.

| Roster               | Workers | Generate time | Games / s | Decisions | Decisions / s | Transitions | Max transitions | Timeouts | On-disk bytes | Bytes / game |
| -------------------- | ------- | ------------- | --------- | --------- | ------------- | ----------- | --------------- | -------- | ------------- | ------------ |
| Default mix          | 1       | 207.90 s      | 1.9       | 62,176    | 299           | 62,639      | 596             | 1,167    | 13,209,899    | 33,025       |
| Default mix          | 8       | 68.37 s       | 5.9       | 62,176    | 909           | 62,639      | 596             | 1,167    | 13,209,899    | 33,025       |
| `random-legal`       | 1       | 244.29 s      | 1.6       | 99,005    | 405           | 99,805      | 596             | 1,997    | 19,842,074    | 49,605       |
| `random-legal`       | 8       | 73.17 s       | 5.5       | 99,005    | 1,353         | 99,805      | 596             | 1,997    | 19,842,074    | 49,605       |
| `heuristic-basic`    | 1       | 378.54 s      | 1.1       | 126,807   | 335           | 127,746     | 505             | 2,370    | 26,165,959    | 65,415       |
| `heuristic-basic`    | 8       | 24.62 s       | 16.2      | 126,807   | 5,151         | 127,746     | 505             | 2,370    | 26,165,959    | 65,415       |
| `heuristic-balanced` | 1       | 146.11 s      | 2.7       | 51,797    | 355           | 52,199      | 178             | 989      | 11,123,453    | 27,809       |
| `heuristic-balanced` | 8       | 33.95 s       | 11.8      | 51,797    | 1,526         | 52,199      | 178             | 989      | 11,123,453    | 27,809       |
| `heuristic-cautious` | 1       | 163.48 s      | 2.4       | 53,389    | 327           | 53,785      | 539             | 975      | 11,325,349    | 28,313       |
| `heuristic-cautious` | 8       | 32.20 s       | 12.4      | 53,389    | 1,658         | 53,785      | 539             | 975      | 11,325,349    | 28,313       |
| `heuristic-bold`     | 1       | 118.17 s      | 3.4       | 45,082    | 382           | 45,395      | 170             | 821      | 9,799,407     | 24,499       |
| `heuristic-bold`     | 8       | 29.21 s       | 13.7      | 45,082    | 1,543         | 45,395      | 170             | 821      | 9,799,407     | 24,499       |

All 4,800 benchmark games finished. None were truncated.

The 8-worker `heuristic-basic` rate is much higher than its 1-worker rate, and higher than the other 8-worker runs. Treat every timing here as a single noisy measurement. Later Phase 4 comparisons should repeat the same commands on the same machine.

Default-mix replay of the 1-worker dataset loaded 62,176 decisions. Compressed table sizes for that dataset:

| Table           | Rows   | Raw bytes   | Compressed bytes |
| --------------- | ------ | ----------- | ---------------- |
| `replays`       | 400    | 20,140,974  | 1,771,362        |
| `public_events` | 63,039 | 39,895,171  | 2,567,809        |
| `seat_events`   | 7,740  | 2,227,558   | 142,870          |
| `actor_inputs`  | 62,176 | 117,310,430 | 4,515,152        |
| `behavior`      | 68,417 | 24,212,378  | 2,181,041        |
| `labels`        | 62,176 | 37,138,501  | 1,972,552        |
| `games`         | 400    | 746,202     | 51,715           |
| Total           |        | 241,671,214 | 13,202,501       |

`random-legal` compressed tables total 19,835,621 bytes for 400 games.

Replay wall times were recorded only for the default and `random-legal` runs, and those logs were not kept with a separate timer beyond the command output. Generation time is the figure reported by the generator itself.

## Semantic golden fixtures

File: `evals/dataset/results/phase4-baseline/phase3-golden.json`

Each game digest covers termination, winner, transitions, decisions, final hash, actions, action probabilities, and turns. A second run reproduced the same combined digest:

`bab1945d1dda0311c5169096c9590656d11e9915ccfe67ecaa2410310174a826`

| Batch                | Games | Finished | Truncated | Decisions |
| -------------------- | ----- | -------- | --------- | --------- |
| Default mix          | 200   | 200      | 0         | 30,105    |
| `random-legal`       | 40    | 40       | 0         | 9,633     |
| `heuristic-basic`    | 40    | 40       | 0         | 12,870    |
| `heuristic-balanced` | 40    | 40       | 0         | 5,235     |
| `heuristic-cautious` | 40    | 40       | 0         | 5,145     |
| `heuristic-bold`     | 40    | 40       | 0         | 4,435     |
| High waiting         | 40    | 0        | 40        | 35,585    |

The high-waiting batch uses 400 waits per thousand and 200 overruns per thousand, with `random-legal`. All 40 games hit the transition limit. That is coverage behaviour, not a natural-batch failure.

The golden projections do not store a separate legal-action list. Replay already checks that every recorded action was accepted by the engine.

The first golden run took about 118 s. The confirming run took about 136 s.

## What this baseline does not show

- It does not measure Phase 4 memory, forgetting, or mixed difficulty.
- Timings are single runs, not medians.
- Peak memory was not recorded.
- Replay duration was not recorded for every roster.
- No Phase 3 deduction was shown to be incorrect during this baseline.

## Source files

- Check logs: `evals/dataset/results/phase4-baseline/*.log`
- Evaluation reports: `evals/dataset/results/smoke.json`, `evals/dataset/results/standard.json`
- Engine evaluation reports: `evals/game-engine/results/`
- Benchmark datasets and logs: `evals/dataset/results/phase4-baseline/bench/`
- Golden fixtures: `evals/dataset/results/phase4-baseline/phase3-golden.json`

The raw logs, datasets, and golden fixtures stay in those gitignored result folders. This Phase 3 summary is the shareable record of the run.
