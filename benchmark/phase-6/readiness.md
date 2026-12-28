# Phase 6 readiness report

## 1. Executive summary

Phase 6 implemented the approved production path for a rating-100 core corpus: resumable blocks, `literature-training-view/3`, TypeScript actor inputs for training and live inference, streaming Python ingestion, and a 1,000-game pilot. The pilot attempted 1,000 games, finished all 1,000, truncated none, and exported 153,568 player-action records. Every exported pilot record was loaded and checked in Python. Mixed-difficulty generation failed the provisional 5% truncation gate and is not production-ready. The 2-million-record production command was not executed.

**CONDITIONALLY READY**

## 2. Baseline and final repository state

Baseline: branch `main`, commit `8a2a4d83b9692aa2c78b0cbf532ec22f8ec5b323`, clean working tree. Generator `0.4.1`. Training view `/2`. Python 166 tests, engine 218, simulator 209, dataset evals 15.

Final: still `main` at the same commit. Changes are uncommitted. Generator `0.5.0`. Training view `/3`. Feature schema 2. Python 174 tests passed, engine 218, simulator 219, dataset evals 15. Smoke evaluation passed after the implementation.

## 3. Implementation details by stage

1. Baseline verification recorded in `baseline.md`. Python CI job added locally and not pushed.
2. Resumable corpus blocks, locks, checksums, resume, and gzip view export.
3. Streaming Python ingestion of JSONL, gzip parts, and corpus view directories.
4. Training, replay, live bridge, and rollouts use TypeScript `ActorInput`.
5. 10-game and 100-game probes passed generation, verification, export, and Python validation.
6. Truncation and J3 pacing experiments completed. Existing hold behavior retained.
7. Memory, truncation, and policy-strength measurements recorded separately.
8. Dataset composition measured on the 100-game probe and the pilot.
9. Smoke correctness evaluation passed. Extended tactical annotation remains deferred.
10. 1,000-game rating-100 pilot completed, including resume and block regeneration.
11. Full pilot ingestion and stratified forward passes completed.
12. Final regression, documentation, and this report.

## 4. Confirmed defects and corrections

- Training-view export previously opened a temporary stream before rejecting the tactical holdout. Rejection now happens first.
- Python stored-split loading broke schema-v1 fixtures. Stored splits are required only for view records.
- Bridge memory recording used the old three-argument signature after `LiveActorSession.record` changed.
- Live actor rows were schema-checked against 32-hex dataset IDs. Live rows now keep caller game IDs.
- Rollout controllers still scored engine observations after rollouts switched to actor inputs. Controllers now score ego-relative actor inputs.
- The first probe validator treated declaration assignment order as significant. It now uses the existing assignment-pair comparison.

## 5. Files changed

Modified tracked files:

- `.github/workflows/ci.yml`
- `docs/AI_IMPLEMENTATION.md`, `docs/DATASET.md`, `docs/DATASET_CONTRACT.md`, `docs/DATASET_EVALS.md`, `docs/DATA_GENERATOR.md`, `docs/TRAINING_sam.md`
- `ml/bridge/engine_server.ts`
- `ml/literature_ai/contracts/events.py`, `ml/literature_ai/contracts/version.py`
- `ml/literature_ai/data/dataset.py`, `ml/literature_ai/data/schema.py`, `ml/literature_ai/data/training_view.py`
- `ml/literature_ai/environments/bridge.py`, `ml/literature_ai/environments/pettingzoo_env.py`
- `ml/literature_ai/inference/agent.py`
- `ml/literature_ai/models/embeddings.py`, `ml/literature_ai/models/transformer.py`
- `ml/literature_ai/training/controllers.py`, `ml/literature_ai/training/rollouts.py`
- `ml/tests/training/test_training_view.py`, `ml/tests/training/view_helpers.py`
- `packages/simulator/README.md`, `packages/simulator/package.json`
- `packages/simulator/src/agents/heuristic.ts`, `packages/simulator/src/agents/types.ts`
- `packages/simulator/src/cli.ts`, `packages/simulator/src/index.ts`
- `packages/simulator/src/loader/compat.ts`, `packages/simulator/src/loader/training.ts`
- `packages/simulator/src/runner/generate.ts`, `packages/simulator/src/runner/pool.ts`, `packages/simulator/src/version.ts`
- `packages/simulator/tests/compat.test.ts`, `packages/simulator/tests/loader.test.ts`

New files:

- `packages/simulator/src/runner/corpus.ts`, `packages/simulator/src/runner/live-actor.ts`
- `packages/simulator/tests/corpus.test.ts`, `packages/simulator/tests/live-actor.test.ts`
- `ml/literature_ai/data/streaming.py`, `ml/literature_ai/data/validate_views.py`, `ml/literature_ai/data/forward_sample.py`
- `ml/tests/training/test_streaming_views.py`, `ml/tests/training/test_actor_parity.py`
- `benchmark/phase-6/`

## 6. Architecture and schema changes

- Canonical tables remain the seven `literature-dataset/2` tables.
- Training intake is `literature-training-view/3`. Metadata stays outside `input`.
- Production schema is `literature-production/1`.
- Feature schema is 2. Observation vectors include two pacing features. Event embeddings consume six authorized extras.
- No new tactical network or auxiliary head was added.
- Transformer architecture and training objectives are unchanged.
- Generator version is `0.5.0`. Memory remains `symbolic-v1.1`.

## 7. All test and evaluation results

| Suite                                 | Result                                                            |
| ------------------------------------- | ----------------------------------------------------------------- |
| Python                                | 174 passed                                                        |
| Engine                                | 218 passed                                                        |
| Simulator                             | 219 passed                                                        |
| Dataset eval unit tests               | 15 passed                                                         |
| Dataset smoke evaluation              | passed in 413.1 s                                                 |
| Corpus recovery tests                 | passed                                                            |
| Live stored-versus-replay actor input | passed                                                            |
| Planted leaks                         | passed                                                            |
| 10-game probe                         | 10 finished, 1,538 views, Python validation passed                |
| 100-game probe                        | 100 finished, 0 truncated, 14,946 views, Python validation passed |
| Pilot verification                    | 1,000 games, 0 failures                                           |

Correctness gates and empirical quality gates are reported separately. Unsupported tactical estimates were not treated as core dataset failures.

## 8. Training and inference parity results

A rating-100 generated game was replayed through `LiveActorSession`. Every stored ACT actor input matched the live input for hand, table, legal actions, history, private history, pacing, and remaining time.

Python encoding ignored metadata, targets, deal-group IDs, and policy IDs. Planted privileged keys were rejected before tensor construction. Twenty-four encoded fixtures produced finite ownership logits.

Rollouts and live selection now consume actor inputs. Strategic features and set beliefs on that path are zeros, matching the current imitation encoder. The legacy observation path remains for older unit tests.

## 9. Truncation and difficulty measurements

Rating 100:

- Smoke natural batch: 100/100 finished, 0 truncated.
- 100-game probe: 0/100 truncated.
- 1,000-game pilot: 0/1,000 truncated. 95% Wilson interval 0.00% to 0.38%, below the 1% limit.
- 1,600-transition sensitivity: 20/20 finished, maximum 375 transitions. Default remains 800.

Mixed difficulty, 24-game screens with the default policy mix:

| Rating | Truncated | Rate  | 95% Wilson interval |
| ------ | --------- | ----- | ------------------- |
| 0      | 16/24     | 66.7% | 46.7% to 82.0%      |
| 25     | 7/24      | 29.2% | 14.9% to 49.2%      |
| 50     | 4/24      | 16.7% | 6.7% to 35.9%       |
| 75     | 2/24      | 8.3%  | 2.3% to 25.9%       |

These screens do not certify a production threshold. The observed rates and lower interval bounds already reject mixed-difficulty production under the provisional 5% limit. A larger confirmation sample was not run because no mixed-difficulty configuration was being approved.

J3 pacing screen, 16 balanced games per cell:

| Rating | Hold  | Floor | Lower bound |
| ------ | ----- | ----- | ----------- |
| 0      | 68.8% | 56.3% | 56.3%       |
| 25     | 37.5% | 18.8% | 37.5%       |
| 50     | 18.8% | 0%    | 0%          |
| 100    | 0%    | 0%    | 0%          |

Intervals overlap. Rating-100 games were identical across modes when the corpus name was held fixed. No correction was adopted. No policy version bump.

Memory retention on the mixed-difficulty screens: mean history 7.58 at rating 0, 14.42 at 25, 26.11 at 50, and 48.90 at 75. Unknown-pacing rates were 88.3%, 78.9%, 66.9%, and 57.1%.

## 10. Policy and strategy diversity

Pilot player-action records by policy:

| Policy             | Records | Imitation                        |
| ------------------ | ------- | -------------------------------- |
| heuristic-balanced | 49,140  | eligible when ACT and authorized |
| heuristic-cautious | 24,195  | eligible when ACT and authorized |
| heuristic-bold     | 23,009  | eligible when ACT and authorized |
| heuristic-basic    | 41,249  | not imitation-eligible           |
| random-legal       | 15,975  | never imitation-eligible         |

Smoke paired deals, 20 deals each:

| Policy versus random | Win rate | 95% interval   |
| -------------------- | -------- | -------------- |
| basic                | 97.5%    | 80.0% to 99.7% |
| cautious             | 100%     | 83.9% to 100%  |
| bold                 | 90.0%    | 69.9% to 97.2% |
| balanced             | 100%     | 83.9% to 100%  |

Basic remains conditional for imitation. All eight action types and all seven decision phases appeared in the pilot export.

## 11. Pilot generation and ingestion results

- Attempted / completed / truncated / failed: 1,000 / 1,000 / 0 / 0
- Player-action records: 153,568
- Total decision records: 155,558
- WAIT records omitted from export: 1,990
- Training-split records: 124,166
- Validation-split records: 15,427
- Test-split records: 13,975
- Ownership-eligible: 153,568
- Imitation-eligible: 96,344
- Value-eligible: 153,568
- Splits: 799 train games, 105 validation, 96 test, 1,000 deal groups
- Duplicate games: 0. Related deal groups: 0. Parent games: 0. All games natural.
- Game indexes: 0 through 999, no gaps
- Game lengths: min 65, median 136, mean 156.59, max 486 transitions
- Maximum observed history: 491
- Difficulty: every exported record is rating 100
- Canonical storage: 33,264,496 bytes
- Exported views: 250,987,502 bytes
- Generation: 293.13 s with 2 workers
- Verification: 147.38 s, 0 failures
- Export: 482.21 s
- Python ingestion: 523.8 records/s across the four blocks
- Free physical memory after generation: 3,567,192 KB
- Two DataLoader workers on all 16 exported view files read 153,568 records, all unique

Observable detector frequencies on all 1,000 pilot games and 155,558 decisions:

| Concept              | Positive | Negative | Ambiguous | Near boundary |
| -------------------- | -------- | -------- | --------- | ------------- |
| opponent_collection  | 142,277  | 1,384    | 5,323     | 6,574         |
| opponent_threat      | 51,700   | 23,561   | 5,559     | 74,738        |
| teammate_opportunity | 75,824   | 47,570   | 0         | 32,164        |
| possible_sacrifice   | 118,452  | 28,656   | 0         | 8,450         |
| opponent_control     | 1,717    | 147,952  | 0         | 5,889         |
| memory_gap           | 0        | 155,558  | 0         | 0             |
| endgame_admin        | 8,988    | 135,574  | 0         | 10,996        |

These detector counts are diagnostic frequencies. They are not approved training targets.

WAIT records were omitted from the default export and are not counted toward the 2-million player-action target.

## 12. Information-isolation results

Planted leak tests passed. Actor inputs reject privileged keys, absolute seats, and holdout rows. Metadata and labels do not change encoded features. Python feature encoding and tensor construction were included. Tactical holdout games are never exported. Stored deal-group splits were preserved. No random action entered the imitation count. Rating-100 memory-gap detectors stayed negative on every pilot decision, which matches complete retention at that rating.

## 13. Reproducibility and recovery results

- Worker count 1 and 2 produced the same game IDs, deal groups, and splits.
- Block size 2 and 4 produced the same game content.
- Resume regenerated a missing block.
- A leftover temporary block was discarded and regenerated.
- A concurrent lock was refused.
- A changed configuration or generator version was refused.
- Pilot `block-00003` was deleted and regenerated. Manifest checksum and games bytes matched.
- View export leftover temporary directories are replaced.
- A later verification of the resumed pilot reported 0 failures.

## 14. Resource measurements

- Generation workers: 2, chosen after a bounded 1/2/4 sample.
- Free RAM during the pilot stayed near 3.3 to 3.6 GiB.
- Disk free before the pilot: about 89 GB.
- Output directory: `C:\Users\aroud\literature-phase6-data`.
- Peak process RAM was not separately instrumented. Free physical memory after generation was 3,567,192 KB of 16,454,352 KB.

## 15. Estimated cost for larger corpora

Pilot yield: 153.568 player-action records per game. Generation: 3.41 games/s. Estimates keep complete games.

| Player-action target | Games  | Generation | Canonical storage | View storage |
| -------------------- | ------ | ---------- | ----------------- | ------------ |
| 100k                 | 652    | 3.2 min    | 22 MB             | 164 MB       |
| 500k                 | 3,256  | 16 min     | 108 MB            | 817 MB       |
| 1M                   | 6,512  | 32 min     | 217 MB            | 1.63 GB      |
| 2M                   | 13,024 | 64 min     | 433 MB            | 3.27 GB      |
| 5M                   | 32,560 | 159 min    | 1.08 GB           | 8.17 GB      |
| 10M                  | 65,120 | 318 min    | 2.17 GB           | 16.3 GB      |

Verification, export, and Python ingestion add roughly the same order of time as generation plus export on the pilot. These are measured extrapolations, not a completed production run.

## 16. Recommended production configuration

- Rating 100 only
- Default roster mix
- Transition limit 800
- Split 80/10/10 by deal group
- Block size 250
- Workers 2
- Output outside the repository and OneDrive
- Training view `/3`
- Mixed-difficulty cells stay out of the production corpus

## 17. Exact production generation and export commands

Do not run these until the owner approves production generation.

```text
npm run simulate -- corpus --out C:\Users\aroud\literature-prod\core --games 13024 --block-size 250 --workers 2 --corpus literature-prod-core --seed <64 hex>
npm run simulate -- corpus-verify --in C:\Users\aroud\literature-prod\core --workers 2
npm run simulate -- export-views --in C:\Users\aroud\literature-prod\core --out C:\Users\aroud\literature-prod\core-views --split all
```

Resume an interrupted corpus with the same seed and configuration plus `--resume`.

13,024 games is the complete-game count needed to reach at least 2 million player-action records at the pilot yield. Recount after generation. WAIT records stay out of the target.

## 18. Remaining limitations

- Mixed-difficulty truncation exceeds 5% at ratings 0, 25, 50, and 75 in the screening samples.
- The live bridge still deals with the older LCG tape and does not advance the clock unless asked.
- Basic remains conditional for imitation.
- Strategic features on the actor-input inference path are zeros, matching current imitation encoding.
- Natural generation assigns one deal group per game index, so this pilot contained no related rotations, team swaps, or descendant games.
- Extended tactical annotation was not run.
- No model was trained.
- The CI workflow change is local and was not pushed.

## 19. Deferred or blocked work

- Extended tactical counterfactual annotation (J7)
- Mixed-difficulty production corpus
- Final 2-million-record generation
- MAPPO, self-play, and any optimizer step
- Pushing the CI workflow change

## 20. Final readiness assessment

| Area                             | Assessment                                                                                         |
| -------------------------------- | -------------------------------------------------------------------------------------------------- |
| Rating-100 core generation       | Ready for owner production approval                                                                |
| Mixed-difficulty generation      | Not production-ready                                                                               |
| Ownership supervision            | Ready on the rating-100 pilot contract                                                             |
| Imitation learning               | Conditionally ready: balanced, cautious, and bold only; basic remains conditional; random excluded |
| Value supervision                | Ready for finished natural rating-100 games; censored outcomes stay ineligible                     |
| Training pipeline ingestion      | Ready for the exported `/3` pilot views                                                            |
| Live model input compatibility   | Ready for rating-100 actor inputs from TypeScript memory; bridge deal and clock limitations remain |
| Experimental tactical annotation | Deferred                                                                                           |

Mandatory unresolved gates: owner approval for the 2-million-record run, and mixed-difficulty quality. The production generation command was not executed.

**CONDITIONALLY READY**
