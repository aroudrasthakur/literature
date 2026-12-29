# Benchmark and phase history

Measured results, decisions and open items from Phases 3 to 6 of the simulator and dataset work. It replaces the separate phase reports, baselines, execution logs and evaluation summaries. Their full text is in Git history up to commit `3d8ff01`.

Each section describes the code at the time it was written. Current behaviour is in [DATA_GENERATOR.md](../docs/DATA_GENERATOR.md), [DATASET.md](../docs/DATASET.md) and [DATASET_EVALS.md](../docs/DATASET_EVALS.md).

## 1. Overview

| Stage                                             | Date       | Commit     | Generator | Outcome                                    |
| ------------------------------------------------- | ---------- | ---------- | --------- | ------------------------------------------ |
| [Phase 3 baseline](#3-phase-3-baseline)           | 2026-12-27 | `8a536891` | `0.3.0`   | Baseline before any memory code            |
| [Phase 4 repaired](#4-phase-4-repaired-baseline)  | 2026-12-27 | `348dcfcf` | `0.4.1`   | Conditionally approved for rating-100 work |
| [Phase 5](#5-phase-5-tactical-evaluation)         | 2026-12-28 | `35c871f`  | `0.4.1`   | Complete, with documented limitations      |
| [Pre-Phase 6](#6-pre-phase-6-readiness)           | 2026-12-28 | `3b2525a`  | `0.4.1`   | READY FOR PHASE 6 EVALUATION WORK          |
| [Phase 6 pilot](#7-phase-6-pilot)                 | 2026-12-28 | `8a2a4d8`  | `0.5.0`   | CONDITIONALLY READY                        |
| [Phase 6 final cleanup](#8-phase-6-final-cleanup) | 2026-12-28 | `20e712b`  | `0.6.0`   | READY FOR RATING-100 PRODUCTION GENERATION |

The commit is the base of each stage. From Phase 4 on, the measured changes were still uncommitted at that point.

In all of these stages no model was trained and no production dataset was generated. Production generation needs owner authorization.

Common setup: Node 24.11.1; 13th Gen Intel Core i7-1360P with 16 logical processors; ruleset `literature-6p-v1.1` version `1.2`; streams `literature-rng/v1`. Evaluations use the public test seed. Seeds are not repeated here; see [Generation seeds in Git](../ml/TRAINING_FOLLOW_UPS.md#generation-seeds-in-git).

### Reading the results

- Victories against `random-legal` are not evidence of optimal or human-level play.
- A higher memory rating is not evidence of stronger play.
- Timings are single runs unless stated otherwise.
- Truncated games are censored. They are not losses.
- Experimental tactical estimates are not approved training targets.

## 2. Open items

### 2.1 Dataset and generation

- Mixed-difficulty generation is not production-ready. Truncation exceeds the provisional 5% limit at ratings 0, 25, 50 and 75.
- Difficulty-strength calibration has not been done.
- Extended tactical annotation (J7) is deferred and has always been reported as `not_run`.
- `heuristic-basic` remains conditional for imitation.
- The Phase 6 pilot views must be exported again before training; see [Export the pilot again](../docs/DATA_GENERATOR.md#export-the-pilot-again).
- After production generation, verify, export and validate the corpus before any training.

Deferred research: lower-difficulty truncation improvements, neural V2 belief-based forgetting, expanded tactical annotation and additional heuristic policies.

### 2.2 Training blockers

Recorded in the final cleanup. They do not corrupt the dataset or the exported actor inputs. Later training issues are in [TRAINING_FOLLOW_UPS.md](../ml/TRAINING_FOLLOW_UPS.md).

| Item                                              | Location                                                                                   | Required later correction                                                                             |
| ------------------------------------------------- | ------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------- |
| Numerical training-inference parity               | `ml/literature_ai/inference/agent.py`, `ml/literature_ai/training/imitation.py`            | Compare trained actor scores with live inference on the same actor inputs                             |
| Partial-memory inference parity                   | `LiteratureAgent.observe` versus `observe_actor_input`                                     | Keep dataset training on TypeScript snapshots; prove live partial-memory play matches those snapshots |
| Zero-filled strategic features and set beliefs    | `observe_actor_input` in `agent.py`; `score_training_view_demonstration` in `imitation.py` | Either keep the documented zero fill or supply authorized features without changing actor inputs      |
| Heuristic disagreement and strategy diversity     | Default roster mix; [TRAINING.md](../docs/TRAINING.md) section 4                           | Measure held-out policy performance before widening imitation                                         |
| Approved imitation policy selection               | `approvedImitationPolicy`                                                                  | Basic remains conditional                                                                             |
| Feature encoding and batch performance            | `ml/literature_ai/models/embeddings.py`                                                    | Measure training throughput on the production views                                                   |
| Ownership generalization across held-out policies | [TRAINING.md](../docs/TRAINING.md) section 4                                               | Evaluate ownership on policies withheld from training                                                 |

### 2.3 MAPPO blockers

| Item                              | Location                                                  | Required later correction                                           |
| --------------------------------- | --------------------------------------------------------- | ------------------------------------------------------------------- |
| Legacy biased shuffle             | `ml/bridge/engine_server.ts` `tapeFromSeed`               | Deal from the approved generator streams                            |
| Logical clock progression         | `engine_server.ts`; `pettingzoo_env.py` `_advance_system` | Advance the clock from the same deadline rules as the generator     |
| Fresh on-policy rollouts          | `ml/literature_ai/training/rollouts.py`                   | Collect new rollouts from the current policy                        |
| Exact retained memory snapshots   | Rollout records store empty `retained_events`             | Reuse the exact retained evidence from the rollout                  |
| Reward and truncated trajectories | `rewards.py`; environment truncation flags                | Keep truncated games censored and separate from terminal rewards    |
| PPO action-ratio compatibility    | Stored `old_log_prob` and action masks                    | Use the same candidate order and probabilities as the acting policy |

## 3. Phase 3 baseline

Commit `8a536891099998c15d2e74214c8b3b5604452123` on `feat/training-data`, clean tree. Generator `0.3.0`, dataset schema `literature-dataset/1`, npm 11.6.2. Engine commit recorded by the evaluator: `a6da344ac60e5e05525c37f8c1371401c8cb6c2e`.

- Engine source hash: `56425cd8bf9797d1a18f2d211666e8ad1c6205e7c2eade196d6e42bda907502f`
- Generator source hash: `989ad189cb90c97a23a9359c4b1740496744aecf270737466e4e728eef54d828`

### 3.1 Checks

| Command                                          | Result                                             | Recorded time                          |
| ------------------------------------------------ | -------------------------------------------------- | -------------------------------------- |
| `npm test`                                       | Passed. Engine 218 tests, backend 36 tests         | Engine 4.44 s, backend 15.61 s         |
| `npm run test:extended`                          | Passed, 1 test                                     | 138.91 s                               |
| `npm run test:simulator`                         | Passed. Simulator 83 tests, dataset evals 15 tests | Simulator 80.0 s, dataset evals 47.8 s |
| `npm run build`                                  | Passed                                             | Vite build 2.93 s                      |
| `npm run eval:game-engine -- --profile smoke`    | Passed, 1239/1239, 100/100 simulations finished    | 5.751 s                                |
| `npm run eval:game-engine -- --profile standard` | Passed, 2142/2142, 1000/1000 simulations finished  | 33.148 s                               |
| `npm run eval:dataset -- --profile smoke`        | Passed                                             | 144.2 s                                |
| `npm run eval:dataset -- --profile standard`     | Passed                                             | 1697.4 s                               |

Typecheck and lint passed. `npm run format:check` failed only because this Windows checkout uses CRLF line endings; `npx prettier --check . --end-of-line auto` passed. Memory behaviour and scenario reachability were not run, which is correct for Phase 3.

Slowest checks, smoke then standard: generation, replay and table rebuild 40.4 s and 288.1 s; actor loader isolation 9 s and 349.3 s; same bytes with 1 and many workers 10.2 s and 356.8 s; policy strength 13.5 s and 269 s; timing independence 23 s and 246.4 s; policy input isolation 3.7 s and 99.5 s; planted leaks 29.2 s and 41.2 s; phase and transition coverage 3.9 s and 30.9 s; shuffle uniformity 6.1 s and 2.2 s. Every other check took under 2 s.

| Batch    | Smoke                   | Standard                                            |
| -------- | ----------------------- | --------------------------------------------------- |
| Natural  | 100 games, 0 truncated  | 1000 games, 0 truncated, median 134 transitions     |
| Random   | 100 games, 0 truncated  | 1000 games, 0 truncated, median 244 transitions     |
| Restless | 20 games, all truncated | 50 games, all truncated at the 800-transition limit |

The restless batch exists for coverage. The 1% truncation limit does not apply to it.

### 3.2 Policy strength

Smoke, 20 deals each against `random-legal`. Phase 4 and Phase 6 smoke runs gave the same figures.

| Policy               | Win rate | Interval       |
| -------------------- | -------- | -------------- |
| `heuristic-basic`    | 0.975    | 0.800 to 0.997 |
| `heuristic-cautious` | 1        | 0.839 to 1     |
| `heuristic-bold`     | 0.900    | 0.699 to 0.972 |
| `heuristic-balanced` | 1        | 0.839 to 1     |

Standard, 300 deals each, no truncated games. The Phase 4 standard run gave the same win rates and intervals.

| Comparison                                        | Win rate | Interval         | Mean set difference |
| ------------------------------------------------- | -------- | ---------------- | ------------------- |
| `heuristic-basic` against `random-legal`          | 0.9967   | 0.9814 to 0.9994 | 4.603               |
| `heuristic-cautious` against `random-legal`       | 1        | 0.9874 to 1      | 4.868               |
| `heuristic-bold` against `random-legal`           | 0.9133   | 0.8760 to 0.9402 | 2.387               |
| `heuristic-balanced` against `random-legal`       | 1        | 0.9874 to 1      | 4.845               |
| `heuristic-balanced` against `heuristic-basic`    | 0.985    | 0.9639 to 0.9938 | 4.285               |
| `heuristic-balanced` against `heuristic-bold`     | 0.615    | 0.5588 to 0.6683 | 0.588               |
| `heuristic-balanced` against `heuristic-cautious` | 0.5383   | 0.4818 to 0.5939 | 0.188               |

The smoke intervals are wide and do not rank the heuristics. The balanced-versus-cautious interval includes one half, so it shows no clear ranking. These are rating-100 results.

### 3.3 Generation speed

One run of 400 games per row. Every dataset replayed with 400 verified games and no failures. All 4,800 games finished. The worker count did not change game counts, decisions or size on disk.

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

The 8-worker `heuristic-basic` rate is far out of line with the other rows. Treat every timing here as a single noisy measurement. Peak memory was not recorded.

Table sizes for the default mix. The `random-legal` tables total 19,835,621 compressed bytes for 400 games.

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

### 3.4 Semantic golden fixture

`phase-4-repaired/phase3-golden.json`. Each game digest covers termination, winner, transitions, decisions, final hash, actions, action probabilities and turns. A second run gave the same combined digest: `bab1945d1dda0311c5169096c9590656d11e9915ccfe67ecaa2410310174a826`. The runs took about 118 s and 136 s.

| Batch                | Games | Finished | Truncated | Decisions |
| -------------------- | ----- | -------- | --------- | --------- |
| Default mix          | 200   | 200      | 0         | 30,105    |
| `random-legal`       | 40    | 40       | 0         | 9,633     |
| `heuristic-basic`    | 40    | 40       | 0         | 12,870    |
| `heuristic-balanced` | 40    | 40       | 0         | 5,235     |
| `heuristic-cautious` | 40    | 40       | 0         | 5,145     |
| `heuristic-bold`     | 40    | 40       | 0         | 4,435     |
| High waiting         | 40    | 0        | 40        | 35,585    |

The high-waiting batch uses `random-legal` with 400 waits and 200 overruns per thousand, and is truncated by design. The golden file does not store legal-action lists; replay already checks that the engine accepted every action.

## 4. Phase 4 repaired baseline

Base commit `348dcfcf02c14cd78cc1e9e9986ec42ea2bf9d42` on `feat/training-data`, with the stage 5.0 repairs. Generator `0.4.1`, dataset schema `literature-dataset/2`, memory `symbolic-v1.1`, belief provider `symbolic/1.1`. The engine source hash is the same as in Phase 3.

- Generator source hash: `62c9371f45c2914dd3cdee3fcca2c8c576e0d6a6c535b7965eda22241a2dba08`

The owner conditionally approved this state for rating-100 tactical scenario development.

### 4.1 Checks

| Check                                                                 | Result                                                    | Recorded time                                 |
| --------------------------------------------------------------------- | --------------------------------------------------------- | --------------------------------------------- |
| Simulator and dataset-eval typecheck                                  | Passed                                                    | 6.6 s                                         |
| `npm run test:simulator`                                              | Passed. Simulator 117 tests, dataset evals 15 tests       | Simulator 102.0 s, dataset evals 43.0 s       |
| Dataset smoke                                                         | Passed                                                    | 275.8 s                                       |
| Dataset standard, 8 workers                                           | Passed                                                    | 1475.1 s                                      |
| Rating-100 golden comparison, 100 games                               | 0 action or outcome mismatches against unrepaired Phase 4 | About 2 minutes, including the prior ablation |
| Rating-100 golden comparison, 440 games                               | 0 mismatches against unrepaired Phase 4                   | 1517.3 s                                      |
| Rating-100 comparison with Phase 3 golden, memory stripped from turns | 440 of 440 match                                          | 429.5 s                                       |

Memory behaviour passed in both profiles. Scenario reachability was not run. Standard natural batch: 1000 games, 0 truncated, median 134 transitions, wins A 502 / B 498. Smoke natural batch: 100 games, 0 truncated, median 131 transitions. The random and restless batches gave the Phase 3 counts.

A separate 1-worker against 8-worker corpus was not regenerated after the repair. The standard profile did confirm identical bytes for 1 and many workers.

### 4.2 Rating sweep

Three games for each of 5 policies and 14 ratings: 0, 10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90, 99 and 100.

| Measure                | Before repair            | After repair               |
| ---------------------- | ------------------------ | -------------------------- |
| Games                  | 210                      | 210                        |
| Crashes                | 45                       | 0                          |
| Finished               | 88                       | 162                        |
| Truncated              | 77                       | 48                         |
| True owner at chance 0 | Present below rating 100 | 0 of 2,702,826 card checks |
| Wrong hard owner       | Present below rating 100 | 0 of 2,702,826 card checks |

The crash messages before the repair were `A card has no remaining candidate` and `A live card has no allowed seat`. After it, every finished or truncated game replayed. Truncation remains common below rating 100, especially for `heuristic-basic`; the 800-transition limit was not changed. Three games per cell are descriptive only, and the sweep is not a difficulty ranking.

### 4.3 Difficulty assignment

Before the repair, `per_seat` and `per_team` gave every seat the same rating, and `teamRatings` was ignored, which left every seat at 100. After it:

- Eight `per_seat` games drew both 0 and 100 across seats.
- Eight `per_team` games gave each team one rating, 20 or 80.
- Eight `teamRatings: [0, 50]` games kept those ratings on the two teams and swapped them with the sides.

A later probe played 16 games, four policies against `random-legal`, with team ratings 0 and 100. All finished. Checks on 2,747 decisions found 0 true owners at chance 0 and 0 wrong hard owners. Policy observations contained no `gameId`, `revision` or `phaseId`.

### 4.4 Memory capacity and speed

| Rating   | 0   | 10  | 20  | 25  | 30  | 40  | 50  | 60  | 70  | 75  | 80  | 90  | 99  | 100       |
| -------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --------- |
| Capacity | 8   | 11  | 14  | 16  | 18  | 24  | 32  | 42  | 56  | 64  | 85  | 152 | 256 | Unlimited |

In the `random-legal` sweep, mean retained public entries rose from 7.5 at rating 0 to 113.3 at rating 99. Rating 100 keeps the complete authorized history. Capacity hits were common at low ratings and rare near 99.

Play below rating 100 is slower because of memory recording and eviction, not belief reconstruction. Before the optimization, a `random-legal` game took about 0.30 s at rating 100 and 6.8 s at rating 99; replaying one seat's memory updates took 5.7 ms and 1,426 ms. The forgetting pass now computes each set's control once and reuses grouped entries. The cached hazard matched the uncached one on every checked entry. No belief cache was added. One profiled game afterwards:

| Rating | `random-legal` play | `heuristic-balanced` play | Belief reconstruction |
| ------ | ------------------- | ------------------------- | --------------------- |
| 0      | 474 ms              | 1,473 ms                  | 340 ms                |
| 50     | 548 ms              | 1,514 ms                  | 202 ms                |
| 99     | 2,087 ms            | 2,127 ms                  | 88 ms                 |
| 100    | 324 ms              | 394 ms                    | 67 ms                 |

In the repaired sweep, `random-legal` took about 3.2 s per game at rating 99 and 0.34 s at rating 100. The gap comes from the capacity of 256 and is a performance limit, not a correctness failure.

### 4.5 Initial-hand prior

Ownership log loss on three `heuristic-balanced` games:

| Rating | With prior | Without prior |
| ------ | ---------- | ------------- |
| 0      | 1.0925     | 1.0925        |
| 50     | 0.8651     | 0.8651        |
| 80     | 0.9780     | 0.9781        |
| 100    | 0.9195     | 0.9195        |

The difference is negligible. The owner later approved keeping the prior.

## 5. Phase 5 tactical evaluation

Stages 5.1 to 5.5 started from `348dcfc` on `feat/training-data`. Stages 5.5 (corrections) to 5.9 were completed from `35c871f` on `main`. The final test run had 184 simulator tests and 15 dataset-eval tests passing; stage 5.4 had 145 simulator tests and the 5.5 pilot 158.

### 5.1 Sampler (stage 5.4)

The sampler conditions only on the acting player's rating-100 memory and current observation. Its target is uniform over the initial deals consistent with that authorized history. It is not a behavioural posterior.

- **Opening positions** deal the other 45 cards uniformly. The compatible count is `45! / (9!)^5`.
- **Later positions** compile the history into initial-owner constraints, propagate them, and search with most-constrained-card order and capacity-aware forward checking. A finished search is a complete enumeration. One that hits its node, time or solution budget returns `inconclusive` and discards partial solutions.
- **Constraints:** the actor's initial and current hand; nine cards per seat; the first successful request fixes the initial owner; an earlier failed request excludes the target; request legality, including the witness-card disjunction; public set locks, volunteers and declaration outcomes; the actor's own declaration assignments. Belief chances are never used as impossibility proofs.
- **Verification:** each deal is replayed once through the engine. Other players' private commands are replaced by any legal command with the same public consequence. Finding one proves feasibility, not probability.
- **Retention:** sets of at most 256 deals are kept in full with weight `1/N`. Larger complete sets are sampled uniformly.
- **Private histories:** a correct declaration by another player determines its assignment. An incorrect declaration, or a vote without a unique voter, leaves several compatible histories. The sampler does not pick one, and continuation is marked unsupported. Original hidden ballots and assignments are never copied.
- **Clock fields** on `selection_opened`, `assignment_started`, `voting_status` and `selection_cancelled` are ignored by replay matching and by the authorized key.

Independent brute-force enumeration matched the sampler exactly on three problems: the last decision of Balanced game 4 (106 s by brute force), the last decision of Cautious game 4, and an authored late position after legal card movement. The reference does not call the constraint compiler.

Opening uniformity: five seeds of 400 deals gave 0.205, 0.210, 0.215, 0.2175 and 0.175 for one seat holding a chosen unseen card. The expected value is 0.2 and the acceptance band is 0.12 to 0.28.

Default budgets were 1,000,000 nodes, 8,000 ms and 20,000 solutions.

| Position                       | Result       | Search   | Verify     |
| ------------------------------ | ------------ | -------- | ---------- |
| Opening, 24 samples            | ok           | 0 ms     | About 4 ms |
| Balanced game 4, last decision | 24 deals     | 47 ms    | 306 ms     |
| Balanced game 2, last decision | 55 deals     | 2,220 ms | 4,450 ms   |
| Balanced game 3, last decision | inconclusive | 8,001 ms | 0 ms       |

Balanced game 2 (step 113) failed before this sampler, and Balanced game 4 (step 131) took 54.9 s for 8 samples. Peak heap was about 178 MB. The largest completed search used 9,338 nodes, and the largest search overall 62,261.

Coverage on 48 positions, games 0 to 5, Balanced and Cautious:

| Stage   | Supported | Inconclusive |
| ------- | --------- | ------------ |
| Opening | 12 / 12   | 0            |
| Early   | 0 / 12    | 12           |
| Middle  | 0 / 12    | 12           |
| Late    | 9 / 12    | 3            |

Three of the 9 supported late positions had ambiguous private histories, so 6 of 12 were usable for continuation. The sample contained no voting phase, endgame assignment, incorrect declaration or assignment timeout. Authored fixtures cover those cases, but they do not replace natural coverage.

### 5.2 Counterfactual pilot (stage 5.5)

`evaluateCounterfactual` replays each compatible deal, applies one legal action and continues with a recorded policy. Predeclared budget:

| Item                    | Value                                                       |
| ----------------------- | ----------------------------------------------------------- |
| Positions               | At most 16                                                  |
| World budget            | Exhaustive, 1 to 64 deals                                   |
| Alternatives            | Original action plus at most 2                              |
| Replicates              | 4 when worlds <= 8, otherwise 2                             |
| Transition limit        | 200 from the decision                                       |
| Primary continuation    | Balanced                                                    |
| Robustness continuation | Cautious on the first 4 positions                           |
| Practical margin        | 2 percentage points                                         |
| Insufficient evidence   | Fewer than 8 finished pairs, or truncation above 20 percent |

The scan covered the last six mined decisions of Balanced and Cautious games 0 to 11 and found 55 supported positions. Ordinary requests, dangerous opponent requests, teammate opportunities, possible sacrifices and game-winning declarations were all covered. No immediately losing declaration was found, and none was manufactured.

| Measurement                             | Value        |
| --------------------------------------- | ------------ |
| Scan time                               | 1,102,801 ms |
| Selected-position sampling time         | 11,472 ms    |
| Selected-position validation time       | 25,316 ms    |
| Candidate-action evaluation time        | 8,352 ms     |
| Unique worlds across selected positions | 223          |
| Balanced continuations                  | 1,060        |
| Truncated Balanced continuations        | 0            |

Balanced classifications as first reported: 0 supported, 9 harmful, 4 ambiguous, 2 inconclusive. That count used a normal interval that treated paired differences as independent, which is not valid here. Re-evaluated with `clustered-paired/1`: **0 supported, 5 harmful, 8 ambiguous, 2 inconclusive**. Cautious on the first 4 positions, with the original interval: 0 supported, 3 harmful, 2 ambiguous, 2 inconclusive.

Examples, with the original intervals:

| Position                                                                  | Alternative         | Mean difference | Interval         | Class     |
| ------------------------------------------------------------------------- | ------------------- | --------------- | ---------------- | --------- |
| Balanced game 0, step 143, B3, 4 worlds, `C:4` from A3                    | `C:2` from A3       | 0               |                  | Ambiguous |
| The same                                                                  | `START_DECLARATION` | -0.3125         | -0.547 to -0.078 | Harmful   |
| Balanced game 2, step 111, A3, 55 worlds, `START_DECLARATION` at 4 points | `D:5` from B1       | -0.182          | -0.254 to -0.109 | Harmful   |
| Cautious game 11, step 115, B2, 60 worlds, `S:9` from A2                  | `START_DECLARATION` | -0.383          |                  | Harmful   |
| The same                                                                  | `S:9` from A1       | -0.467          |                  | Harmful   |

Cautious game 4, step 117 had 1 world and 4 finished pairs, so both of its comparisons were inconclusive. These results depend on the continuation policy. No action is labelled globally optimal.

Recommendations that still apply: keep unsupported and inconclusive positions out of any tactical label set; search a wider natural sample for immediately losing declarations; prefer one decision per game in a larger pilot; record Balanced and Cautious separately; keep actual-state evaluations diagnostic; do not add these estimates to a production dataset.

### 5.3 Estimator and declaration plans

The `clustered-paired/1` rules are in [DATA_GENERATOR.md](../docs/DATA_GENERATOR.md) section 9.2. Two are specific to this evaluation: candidates are predeclared from authorized information and never chosen after seeing outcomes, and truncation above 20 percent is inconclusive. A lower bound above `+0.02` is `supported`, an upper bound below `-0.02` is `harmful`, and any other interval is `ambiguous`. The tactical holdout uses corpus `tactical-holdout` and authored deals; a branch of a holdout game keeps the holdout corpus, deal group and split. Censoring bounds were checked against known-answer fixtures, including unequal finished counts across worlds.

A declaration plan applies `START_DECLARATION`, then an authorized set choice, then an authorized assignment. Authored fixtures, built through legal engine transitions:

| Fixture                                    | Result                                                                                                     |
| ------------------------------------------ | ---------------------------------------------------------------------------------------------------------- |
| Beneficial alternative                     | A correct declaration plan scores the set                                                                  |
| Harmful alternative                        | A request compared with a correct declaration is not labelled supported                                    |
| Neutral alternative                        | Two opening requests can be compared                                                                       |
| Immediately losing declaration             | A wrong match-point declaration ends the game for the opponents                                            |
| Needless sacrifice                         | An incorrect declaration awards the opponents a point and is not forced to `supported`                     |
| Potentially beneficial strategic sacrifice | An incorrect declaration can empty the declarer and give a teammate the turn; no supported label is forced |
| Sacrifice the teammate cannot exploit      | The selected teammate has no complete set to declare                                                       |

An incorrect declaration hands the turn to a teammate only when it empties the declarer. Some fixture samples still hit the sampler time budget; they keep the engine outcome and get no classification.

Validated information sets are reused by authorized key and budget, never by hidden deal. Compile time on late positions was 3 ms. Enumeration plus one reuse took 1,010 ms, with 8 cache hits, 24 misses and 8 enumerations avoided below rating 100. An assignment timeout by the acting seat no longer fails constraint compilation.

### 5.4 Bounded profiles (stage 5.8)

| Item                                           | Smoke                                                         | Standard                                                      |
| ---------------------------------------------- | ------------------------------------------------------------- | ------------------------------------------------------------- |
| Dataset profile                                | Passed in 484.6 s                                             | Passed in 1,861.3 s                                           |
| Tactical time                                  | 124.7 s                                                       | 256.7 s                                                       |
| Games / positions                              | 4 / 4                                                         | 8 / 8                                                         |
| Worlds / replicates / transitions              | 64 / 2 / 60                                                   | 64 / 2 / 80                                                   |
| Experimental rows                              | 3                                                             | 6                                                             |
| Supported / harmful / ambiguous / inconclusive | 0 / 0 / 1 / 2                                                 | 0 / 0 / 1 / 5                                                 |
| Unsupported scan outcomes                      | 6 search-time                                                 | 9 search-time, 7 solution-budget, 2 no authorized alternative |
| Concepts seen                                  | Opponent collection, teammate opportunity, possible sacrifice | The same, plus opponent threat                                |

The inconclusive rows had too few finished pairs or were fully truncated by the transition limit. No row became a policy target. Isolation checks covered deal groups, rotation-invariant fingerprints, branches and ancestors, holdout exclusion, privileged actions, actual-state estimates, forgotten information and a planted `tacticalEstimate` field.

### 5.5 Supported regime and gaps

Restricted V1 tactical evaluation accepts rating 100 only, opening-deal sampling, positions whose enumeration completed, continuation when the private history is `none` or `determined`, and exhaustive evaluation of 1 to 64 compatible deals.

Unsupported or inconclusive: ratings below 100; incomplete enumeration; ambiguous private histories, including most incorrect declarations and unseen ballots; more than 64 compatible deals; early and middle positions beyond the enumeration budget; declaration plans that cannot be completed from authorized information. These positions may still be used for ordinary gameplay training.

Missing natural coverage: immediately losing declarations, supported sacrifices, any `supported` classification, and game-winning declaration labels as approved targets.

## 6. Pre-Phase 6 readiness

Base commit `3b2525a` on `main`. The sampler was not changed and the 19-minute mining scan was not repeated.

### 6.1 Estimator defects

`clustered-paired/1` accepted invalid paired differences. A NaN gave a null mean and an `ambiguous` label. A difference of 2 gave a `supported` label with an interval outside `[-1, 1]`. Valid samples could also give intervals outside that range: eight replicates of +1 in one world gave about `[0.721, 1.279]`. The estimator now rejects non-finite, non-integer and out-of-range inputs, computes the interval, then intersects the reported bounds with `[-1, 1]`. The unconstrained interval is kept for inspection, and sidecar rows outside the range are rejected.

Fixed-seed coverage experiment: 400 trials, 4 worlds, 4 replicates, Bernoulli paired differences. The experiment seeds were chosen in advance and are in `pre-phase-6-stats-coverage.json`.

| True mean | Coverage | Supported rate | Harmful rate | False-positive rate |
| --------- | -------- | -------------- | ------------ | ------------------- |
| 0         | 0.950    | 0.025          | 0.025        | 0.050               |
| 0.5       | 0.940    | 0.485          | 0            |                     |
| -0.5      | 0.923    | 0              | 0.445        |                     |

These figures do not establish calibrated 95 percent coverage for every tactical design.

### 6.2 Training contract decision

The simulator wrote `literature-dataset/2` while Python accepted only integer schema version 1. Converting silently would have dropped remaining time, private events, partial-memory snapshots, deal-group isolation, censored truncation and memory versions, so the conversion is refused.

| Topic                                                                            | Finding at the time                                  |
| -------------------------------------------------------------------------------- | ---------------------------------------------------- |
| Card and seat identifiers                                                        | Compatible                                           |
| Schema version, tables, observation shape, event shapes                          | Incompatible without an approved contract change     |
| Private events, partial memory, remaining time, truncation, deal groups, holdout | Cannot be carried into schema version 1 without loss |
| Tactical sidecar                                                                 | Must stay out of actor inputs and approved targets   |

The owner approved these decisions on 2026-12-28. All are implemented:

1. `literature-dataset/2` with an adapter view replaces Python schema version 1. The view was `literature-training-view/2` and is now `/3`.
2. Python event types accept `own_ballot` and `own_declaration`.
3. Training consumes ego-relative actor inputs from TypeScript. Python does not reimplement projection or memory.
4. Splits isolate `dealGroupId` instead of `gameId`.
5. Truncated outcomes are carried as `censored`.
6. The experimental initial-hand prior is kept.

The current contract is [DATASET.md](../docs/DATASET.md) section 13. A two-game export gave 587 views and a truncated export 19, all `censored`; Python loaded every one and matched each action to the legal mask.

### 6.3 Results

Simulator tests rose from 184 to 208; engine 218, dataset evals 15 and Python 161 were unchanged. Dataset smoke passed in 434.4 s and standard in 2967.2 s, with the same tactical classifications as in Phase 5. Eight of 8 rating-100 Balanced games replayed to the same final hash.

Bounded Phase 4 review, 4 Balanced games each. No Phase 4 correctness defect was found, and nothing was retuned.

| Rating | Finished | Truncated | Crashed | Elapsed |
| ------ | -------- | --------- | ------- | ------- |
| 40     | 3        | 1         | 0       | 14.9 s  |
| 99     | 4        | 0         | 0       | 11.5 s  |
| 100    | 4        | 0         | 0       | 1.5 s   |

## 7. Phase 6 pilot

Base commit `8a2a4d83b9692aa2c78b0cbf532ec22f8ec5b323` on `main`. Python 3.12.3. Output went to `C:\Users\aroud\literature-phase6-data`.

It added resumable corpus blocks (`literature-production/1`), `literature-training-view/3`, feature schema 2, TypeScript actor inputs for training and live inference, streaming Python ingestion and the generator version `0.5.0`. The seven `literature-dataset/2` tables were kept.

Tests went from Python 166, engine 218, simulator 209 and dataset evals 15 to Python 174, engine 218, simulator 219 and dataset evals 15. The first backend run failed two Convex tests with `RATE_LIMITED`; an immediate rerun passed 36/36. Dataset smoke passed in 413.1 s.

Defects fixed: the view export opened a temporary stream before rejecting the tactical holdout; stored-split loading broke version 1 fixtures; bridge memory recording used an old signature; live rows were checked against 32-hex dataset IDs; rollout controllers scored engine observations after rollouts moved to actor inputs; the first probe validator treated assignment order as significant.

### 7.1 Pilot results

| Measure                                    | Value                                                 |
| ------------------------------------------ | ----------------------------------------------------- |
| Attempted / completed / truncated / failed | 1,000 / 1,000 / 0 / 0                                 |
| Player-action records                      | 153,568                                               |
| Total decision records                     | 155,558, of which 1,990 `WAIT` rows were not exported |
| Train / validation / test records          | 124,166 / 15,427 / 13,975                             |
| Train / validation / test games            | 799 / 105 / 96, in 1,000 deal groups                  |
| Ownership-eligible and value-eligible      | 153,568 each                                          |
| Imitation-eligible, as first exported      | 96,344; corrected to 91,660 in section 8.2            |
| Game length                                | Min 65, median 136, mean 156.59, max 486 transitions  |
| Maximum observed history                   | 491                                                   |
| Canonical storage / exported views         | 33,264,496 / 250,987,502 bytes                        |
| Generation, 2 workers                      | 293.13 s, 3.41 games/s                                |
| Verification / export                      | 147.38 s, 0 failures / 482.21 s                       |
| Python ingestion                           | 523.8 records/s                                       |
| Free memory after generation               | 3,567,192 KB of 16,454,352 KB                         |

There were no duplicate games, gaps in the game index, or related deal groups. Two DataLoader workers read all 153,568 records from the 16 view files, all unique. Deleting and regenerating `block-00003` gave the same manifest checksum and games bytes.

| Policy             | Records |
| ------------------ | ------- |
| heuristic-balanced | 49,140  |
| heuristic-cautious | 24,195  |
| heuristic-bold     | 23,009  |
| heuristic-basic    | 41,249  |
| random-legal       | 15,975  |

All eight action types and all seven decision phases appeared. Earlier probes: 10 games gave 1,538 views and 100 games gave 14,946, with 0 truncated and Python validation passed. On 8 games, 1, 2 and 4 workers took 5.13 s, 2.74 s and 2.73 s, so production uses 2 workers.

Observable detector counts over 155,558 decisions. They are diagnostic frequencies, not training targets.

| Concept              | Positive | Negative | Ambiguous | Near boundary |
| -------------------- | -------- | -------- | --------- | ------------- |
| opponent_collection  | 142,277  | 1,384    | 5,323     | 6,574         |
| opponent_threat      | 51,700   | 23,561   | 5,559     | 74,738        |
| teammate_opportunity | 75,824   | 47,570   | 0         | 32,164        |
| possible_sacrifice   | 118,452  | 28,656   | 0         | 8,450         |
| opponent_control     | 1,717    | 147,952  | 0         | 5,889         |
| memory_gap           | 0        | 155,558  | 0         | 0             |
| endgame_admin        | 8,988    | 135,574  | 0         | 10,996        |

A replayed rating-100 game gave the same live and stored actor input for every `ACT` row. Twenty-four encoded fixtures produced finite ownership logits. Forward passes used initialized weights and no optimizer steps.

### 7.2 Truncation and difficulty

At rating 100, the smoke batch, the 100-game probe and the pilot had no truncated games. The pilot's 95% Wilson interval is 0.00% to 0.38%, below the 1% limit. With a 1,600-transition limit, 20 of 20 games finished, at most 375 transitions long. The default stays at 800.

Mixed-difficulty screens of 24 games, default policy mix:

| Rating | Truncated | Rate  | 95% Wilson interval | Mean history | Unknown pacing |
| ------ | --------- | ----- | ------------------- | ------------ | -------------- |
| 0      | 16/24     | 66.7% | 46.7% to 82.0%      | 7.58         | 88.3%          |
| 25     | 7/24      | 29.2% | 14.9% to 49.2%      | 14.42        | 78.9%          |
| 50     | 4/24      | 16.7% | 6.7% to 35.9%       | 26.11        | 66.9%          |
| 75     | 2/24      | 8.3%  | 2.3% to 25.9%       | 48.90        | 57.1%          |

These reject mixed-difficulty production under the provisional 5% limit. No larger sample was run.

Pacing experiment (J3), truncation over 16 balanced games per cell:

| Rating | Hold  | Floor | Lower bound |
| ------ | ----- | ----- | ----------- |
| 0      | 68.8% | 56.3% | 56.3%       |
| 25     | 37.5% | 18.8% | 37.5%       |
| 50     | 18.8% | 0%    | 0%          |
| 100    | 0%    | 0%    | 0%          |

The intervals overlap, so no correction was adopted. Production policies keep `unknownPacing=hold`, and rating-100 games were identical across modes.

### 7.3 Scaling estimates

Extrapolated from 153.568 player-action records per game. Verification, export and ingestion add about as much time as generation and export did in the pilot.

| Player-action target | Games  | Generation | Canonical storage | View storage |
| -------------------- | ------ | ---------- | ----------------- | ------------ |
| 100k                 | 652    | 3.2 min    | 22 MB             | 164 MB       |
| 500k                 | 3,256  | 16 min     | 108 MB            | 817 MB       |
| 1M                   | 6,512  | 32 min     | 217 MB            | 1.63 GB      |
| 2M                   | 13,024 | 64 min     | 433 MB            | 3.27 GB      |
| 5M                   | 32,560 | 159 min    | 1.08 GB           | 8.17 GB      |
| 10M                  | 65,120 | 318 min    | 2.17 GB           | 16.3 GB      |

## 8. Phase 6 final cleanup

Base commit `20e712b` on `main`. Generator `0.6.0`.

### 8.1 Gaps closed

- **Player-action target.** `runCorpus` planned a fixed game count, so a record target was not guaranteed. `--player-actions` now counts `ACT` rows, keeps complete blocks and reports the overshoot. A target smaller than one game still keeps that game.
- **Split isolation.** `splitConflicts` compared deal groups and rotational fingerprints inside one directory. It now also compares `relatedDealKey` (team swaps), missing groups, duplicate games and every block. `isolateCorpora` does the same across directories.
- **Imitation eligibility.** Every authorized `ACT` of an approved policy was admitted. It now also requires a policy decision source and more than one legal action. Python recomputes the flags and rejects conflicts.
- **Recovery.** Fault-injection tests cover interruption around write, verify and rename; missing, extra and overlapping blocks; checksum and row-count faults; disk full; live and stale locks; corrupted gzip; worker failure; and changed seed, configuration, memory version or generator version.

Planted tests detect the same deal group or fingerprint in two splits, rotation, team swap, parent, child and grandchild groups, missing `dealGroupId`, duplicates, and cross-block, cross-shard and cross-corpus copies.

### 8.2 Corrected imitation count

| Count                                      |   Value |
| ------------------------------------------ | ------: |
| Player-action records                      | 153,568 |
| Previous imitation-eligible                |  96,344 |
| Corrected imitation-eligible               |  91,660 |
| Forced records                             |   6,331 |
| Forced records previously marked imitation |   4,684 |

The corrected share is 59.69%, or about 1,193,738 imitation examples in 2 million records. The original pilot views carry the old flags and are refused. The canonical pilot blocks remain usable.

### 8.3 Results

Engine 218, backend 36, simulator 236, dataset evals 15 and Python 184 tests passed, with typecheck, ESLint, Prettier (`--end-of-line auto`) and Ruff. Dataset standard passed in 3037.1 s. Dataset smoke passed; its report recorded 583.4 s, while the readiness report and the execution log recorded 587.7 s. The standard natural batch had 1,000 finished games, 0 truncated and 150,687 `ACT` rows.

Release gates, all passed on generator `0.6.0`:

| Release gate                                       | Evidence                                         | Run again                   |
| -------------------------------------------------- | ------------------------------------------------ | --------------------------- |
| Zero unhandled simulator crashes                   | Simulator tests; smoke; standard                 | After production generation |
| Zero engine invariant violations                   | Engine tests; replay in smoke and standard       | After production generation |
| Zero unexplained replay mismatches                 | `verifyDataset`; smoke; standard                 | After production generation |
| Zero unauthorized actor-information leaks          | Actor loader isolation; planted leaks            | After production generation |
| All mandatory planted leaks detected               | `Planted leaks`                                  | No                          |
| Zero illegal recorded actions                      | Replay and table rebuild                         | After production generation |
| Zero action-mask mapping discrepancies             | Python `selected_ego_index`; training-view tests | After production export     |
| Zero cross-split deal-group or fingerprint leakage | Split isolation; planted related-deal tests      | After production generation |
| Valid canonical and training-view schemas          | Schema checks; Python `validate_views`           | After production export     |
| Valid manifests and checksums                      | `corpus-verify`; Python checksum checks          | After production generation |
| Correct objective-specific record filtering        | Eligibility tests; imitation loss guard          | After production export     |
| Correct censored-outcome handling                  | Loader, eligibility and Python value tests       | No                          |
| No experimental tactical training targets          | Holdout and sidecar exclusion tests              | No                          |
| Deterministic generation and recovery              | Worker-byte check; resume tests                  | After production generation |
| Rating-100 natural truncation within 1%            | Truncation by policy, 0 truncated                | After production generation |

Extended tactical annotation was `not_run` and is not claimed as passed.

### 8.4 Performance

Target of 400 `ACT` records, block size 2, random roster:

| Workers | Games | ACT | Overshoot | Generate | Verify | Export |        Disk | Parent RSS after |
| ------: | ----: | --: | --------: | -------: | -----: | -----: | ----------: | ---------------: |
|       1 |     2 | 525 |       125 |   4.49 s | 0.64 s | 1.77 s | 1,460,369 B |           300 MB |
|       2 |     2 | 525 |       125 |   3.25 s | 1.56 s | 2.10 s | 1,460,369 B |           456 MB |

Workers are threads, so the parent RSS includes them. The 2-worker sample ran second in the same process. Free memory stayed between 2.73 GB and 3.30 GB of 16.85 GB.

The CLI probe asked for 200 records and wrote 2 games with 228, an overshoot of 28. Generate, resume, verify, export and Python validation all passed. Validation took 1.96 s (116.6 records/s), with about 210 MB RSS and a 594 KB tracemalloc peak.

Estimates for 2 million records with 2 workers, from the pilot: 53 blocks of 250 games (about 13,250 games); 65 min generation, 33 min verification and 107 min export; 440 MB canonical and 3.3 GB of views. The plan has since changed to two machines with 1 million records in total. Current commands and settings are in [DATA_GENERATOR.md](../docs/DATA_GENERATOR.md) section 10.

### 8.5 Readiness

| Area                          | Assessment                                                                                               |
| ----------------------------- | -------------------------------------------------------------------------------------------------------- |
| Rating-100 dataset generation | Ready for owner-authorized production generation                                                         |
| Ownership training            | Data path ready; no model trained                                                                        |
| Imitation training            | Data path ready for balanced, cautious and bold after forced-action exclusion; basic remains conditional |
| Value training                | Ready for finished rating-100 games; truncated outcomes stay censored                                    |
| MAPPO                         | Not ready                                                                                                |
| Mixed-difficulty generation   | Not ready                                                                                                |

**READY FOR RATING-100 PRODUCTION GENERATION**

## 9. Files in this directory

These JSON files and scripts are the raw evidence. Evaluation runs write to `evals/dataset/results/`, so they cannot overwrite them.

| Path                                                     | Content                                                                                  |
| -------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| `phase-4-repaired/smoke.json`, `standard.json`           | Repaired Phase 4 evaluations                                                             |
| `phase-4-repaired/sweep-before.json`, `sweep-after.json` | 210-game rating and policy sweeps                                                        |
| `phase-4-repaired/golden-100.json`, `golden-440.json`    | Rating-100 comparisons with unrepaired Phase 4                                           |
| `phase-4-repaired/golden-440-phase3.json`                | Rating-100 comparison with the Phase 3 golden fixture                                    |
| `phase-4-repaired/phase3-golden.json`                    | Phase 3 semantic golden fixture                                                          |
| `phase-4-repaired/prior-ablation.json`                   | Initial-hand prior ablation                                                              |
| `phase-5-stage-5.4-coverage.json`                        | Sampler coverage                                                                         |
| `phase-5-stage-5.5-pilot.json`                           | Counterfactual pilot                                                                     |
| `phase-5-tactical-*.json`                                | Estimator corrections and bounded tactical profiles                                      |
| `pre-phase-6-stats-coverage.json`                        | Estimator coverage experiment                                                            |
| `phase-6/`                                               | Probes, pilot, diagnostics, pacing, memory, smoke evaluation, scripts and stage progress |
| `phase-6/final-cleanup/`                                 | Final evaluations, eligibility, resource and Python measurements, scripts and progress   |
