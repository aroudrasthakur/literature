# Phase 6 final cleanup readiness report

## 1. Executive summary

This cleanup closed the remaining rating-100 dataset gaps after the Phase 6 pilot. Corpus generation can now stop at a player-action target, split isolation covers related deals across blocks, shards and corpora, and imitation eligibility is decided per decision. Smoke and standard dataset evaluations passed on generator `0.6.0`. The 2-million-record production run was not executed. No model was trained.

**READY FOR RATING-100 PRODUCTION GENERATION**

Owner authorization is still required before that run. Training, MAPPO and mixed-difficulty generation remain separate later stages.

## 2. Baseline repository state

- Branch `main`, commit `20e712b`, clean at the start of this cleanup.
- Generator `0.5.0`. Canonical schema `literature-dataset/2`. Training view `literature-training-view/3`. Feature schema 2. Memory `symbolic-v1.1`.
- Phase 6 pilot: 1,000 finished games, 0 truncated, 153,568 player-action records, 96,344 previously imitation-eligible records.
- Confirmed remaining gaps are listed in `baseline.md`.

## 3. Confirmed remaining defects

1. Production generation used a game count derived from average yield, so 2 million player-action records were not guaranteed.
2. Split checks covered deal groups and rotational fingerprints inside one directory. Team swaps, cross-block ranges, cross-shard exports and multiple corpora were not checked together.
3. Imitation admitted every authorized `ACT` from balanced, cautious and bold policies, including forced single-legal-action decisions and conflicting metadata.
4. Recovery tests did not cover the full interruption and integrity list.
5. Peak process memory was not instrumented. Standard evaluation had not been rerun on the Phase 6 implementation.
6. Documentation still described game-count production commands.

## 4. Root causes and corrections

- `runCorpus` planned a fixed game count. It now accepts a player-action target, counts `ACT` rows only, keeps complete blocks, and reports overshoot.
- `splitConflicts` compared deal groups and fingerprints only. It now also compares `relatedDealKey`, missing groups, duplicate games, and deals collected from every block. `isolateCorpora` applies the same check across directories.
- `decisionMetadata` treated approved-policy `ACT` rows as imitation examples. Imitation now requires an approved `/1` policy, authorized natural play, a policy decision source, and more than one legal action. Python recomputes the flags and rejects conflicts.
- Recovery hooks now interrupt write, verify, rename and lock paths. View checksum, row-count and missing-shard faults are rejected by the Python loader.

## 5. Files changed

Modified:

- `docs/AI_IMPLEMENTATION.md`, `docs/DATASET.md`, `docs/DATASET_CONTRACT.md`, `docs/DATASET_EVALS.md`, `docs/DATA_GENERATOR.md`, `docs/ROADMAP.md`, `docs/TRAINING_sam.md`
- `evals/dataset/checks/tables.ts`
- `ml/README.md`
- `ml/literature_ai/data/dataset.py`, `streaming.py`, `training_view.py`, `validate_views.py`
- `ml/literature_ai/inference/agent.py`, `ml/literature_ai/training/imitation.py`, `rollouts.py`
- `ml/tests/training/test_actor_parity.py`, `test_training_view.py`, `view_helpers.py`
- `packages/simulator/README.md`, `package.json`
- `packages/simulator/src/cli.ts`, `index.ts`, `loader/training.ts`, `record/split.ts`, `record/verify.ts`, `record/verify-shard.ts`, `runner/corpus.ts`, `version.ts`
- `packages/simulator/tests/corpus.test.ts`, `isolation.test.ts`, `loader.test.ts`

Added:

- `packages/simulator/tests/target.test.ts`, `eligibility.test.ts`, `recovery.test.ts`
- `ml/tests/training/test_eligibility.py`, `test_split_isolation.py`
- `benchmark/phase-6/final-cleanup/`

## 6. Player-action-target implementation

`--player-actions N` generates complete blocks in index order. After each verified block the corpus adds that block's `ACT` count. Generation stops when the cumulative count reaches the target. The last block is kept whole, so the corpus may overshoot. `WAIT` rows, diagnostics, replay-only rows and tactical estimates are not counted.

`--games` and `--player-actions` together are rejected. Zero, negative and non-integer targets are rejected. Resume recounts finished blocks and continues only if the target is still unmet. Worker count does not change the stopping rule, because blocks are committed in index order.

A target smaller than one game still keeps that complete game. The CLI probe requested 200 player-action records, wrote 2 games and 228 records, and overshot by 28.

## 7. Split-isolation results

Stored splits remain authoritative. Conflicting related deals are rejected.

Planted tests detect:

- The same deal group in two splits
- The same fingerprint under different game IDs
- Seat rotation
- Team swap through `relatedDealKey`
- Parent, child and grandchild groups crossing splits
- Missing `dealGroupId`
- Duplicate games
- Cross-block and cross-shard planted copies
- Cross-corpus copies of a generated deal
- Python rejection of cross-split deal groups, duplicate decisions, missing groups, cross-shard leaks, missing shards and wrong row counts

Natural generation still assigns one deal group per game index. The new checks matter when related, rotated, swapped or descendant games are added later.

## 8. Objective-eligibility results

Eligibility is decided per decision.

- Ownership: authorized natural observations, including finished and truncated games, using the approved ownership mask.
- Imitation: `heuristic-balanced/1`, `heuristic-cautious/1` and `heuristic-bold/1` only. Basic remains conditional and is not imitation-eligible. Random actions, random fallbacks, privileged actions, `WAIT` rows and forced single-legal-action decisions are excluded. Forced records remain available for ownership and value use.
- Value: finished games only. Truncated games stay censored. A censored outcome is never treated as a loss, draw or zero.

Pilot recount from the existing `/3` views, using raw records because those exports still carry the old imitation flags:

| Count                                      |   Value |
| ------------------------------------------ | ------: |
| Player-action records                      | 153,568 |
| Previous imitation-eligible                |  96,344 |
| Corrected imitation-eligible               |  91,660 |
| Forced records                             |   6,331 |
| Forced records previously marked imitation |   4,684 |

Corrected imitation share: 91,660 / 153,568 = 59.69%. Expected imitation examples in 2 million player-action records: about 1,193,738.

Existing Phase 6 pilot views must be re-exported before training. The stricter Python parser rejects the old forced-action imitation flags. Canonical pilot blocks remain usable.

## 9. Recovery and integrity results

Fault-injection tests cover interruption after canonical write, after block write, after verification, before rename and after rename; missing, extra and overlapping blocks; checksum mismatch; disk-full injection; live and stale locks; corrupted gzip; checksum and row-count faults; worker failure; and changed seed, configuration, memory version and generator version.

A recovered corpus matched the uninterrupted reference in the resume tests. Concurrent invocation is refused while a live lock exists. A stale lock is recovered.

## 10. New test cases

Simulator:

- `target.test.ts`: 10 cases covering the required target, resume, worker, WAIT, truncation, uniqueness and export-count checks
- `isolation.test.ts`: planted deal, rotation, team-swap, parent, resume and cross-block/shard/corpus checks
- `eligibility.test.ts`: approved, random, forced, WAIT, privileged, unknown version, truncated value and mixed-policy filtering
- `recovery.test.ts`: interruption, integrity, disk-full, lock, view-shard and worker-failure checks

Python:

- `test_eligibility.py`: approved, random, fallback, forced, WAIT, privileged, holdout, missing source, value, ownership mask, conflict and empty-batch cases
- `test_split_isolation.py`: cross-split groups, duplicate decisions, missing groups, cross-shard leaks, missing shards and wrong row counts

Dataset evals now also plant a team-swap related-deal conflict.

## 11. Final regression results

| Suite                              | Result             |
| ---------------------------------- | ------------------ |
| Game engine                        | 218 passed         |
| Backend                            | 36 passed          |
| Simulator                          | 236 passed         |
| Dataset evaluation unit tests      | 15 passed          |
| Python                             | 184 passed         |
| Typecheck                          | passed             |
| ESLint                             | passed             |
| Prettier `--end-of-line auto`      | passed             |
| Ruff check and format              | passed             |
| Dataset smoke evaluation           | passed in 587.7 s  |
| Dataset standard evaluation        | passed in 3037.1 s |
| Extended tactical release workload | not_run            |

Standard natural batch: 1,000 finished games, 0 truncated, 150,687 `ACT` rows. Every natural policy truncated 0 games.

## 12. Full release-gate traceability table

| Required release gate                              | Existing test or evaluation                      | Version tested                      | Configuration tested                | Most recent result | Still valid | Another run required                   |
| -------------------------------------------------- | ------------------------------------------------ | ----------------------------------- | ----------------------------------- | ------------------ | ----------- | -------------------------------------- |
| Zero unhandled simulator crashes                   | Simulator tests; smoke; standard                 | generator `0.6.0`                   | smoke and standard profiles         | passed             | yes         | after production generation            |
| Zero engine invariant violations                   | Engine tests; replay in smoke and standard       | engine `literature-6p-v1.1` / `1.2` | smoke and standard                  | passed             | yes         | after production generation            |
| Zero unexplained replay mismatches                 | `verifyDataset`; smoke; standard                 | `0.6.0`                             | smoke and standard                  | passed             | yes         | after production generation            |
| Zero unauthorized actor-information leaks          | Actor loader isolation; planted leaks            | `0.6.0`                             | smoke and standard                  | passed             | yes         | after production generation            |
| All mandatory planted leaks detected               | `Planted leaks`                                  | `0.6.0`                             | smoke and standard                  | passed             | yes         | no                                     |
| Zero illegal recorded actions                      | Replay and table rebuild                         | `0.6.0`                             | smoke and standard                  | passed             | yes         | after production generation            |
| Zero action-mask mapping discrepancies             | Python `selected_ego_index`; training-view tests | view `/3`                           | probe views and unit tests          | passed             | yes         | after production export                |
| Zero cross-split deal-group or fingerprint leakage | Split isolation; planted related-deal tests      | `0.6.0`                             | smoke, standard, unit tests         | passed             | yes         | after production generation            |
| Valid canonical and training-view schemas          | Schema checks; Python `validate_views`           | `/2` and `/3`                       | smoke, standard, CLI probe          | passed             | yes         | after production export                |
| Valid manifests and checksums                      | `corpus-verify`; Python checksum checks          | `literature-production/1`           | CLI probe and recovery tests        | passed             | yes         | after production generation            |
| Correct objective-specific record filtering        | Eligibility tests; imitation loss guard          | `0.6.0` / view `/3`                 | unit tests and CLI probe            | passed             | yes         | after production export                |
| Correct censored-outcome handling                  | Loader, eligibility and Python value tests       | view `/3`                           | unit tests                          | passed             | yes         | no                                     |
| No experimental tactical training targets          | Holdout and sidecar exclusion tests              | `literature-tactical/1`             | simulator and Python tests          | passed             | yes         | no                                     |
| Deterministic generation and recovery              | Worker-byte check; resume tests                  | `0.6.0`                             | smoke, standard, recovery tests     | passed             | yes         | after production generation            |
| Rating-100 natural truncation within 1%            | Truncation by policy                             | `0.6.0`                             | standard natural and random batches | 0 truncated        | yes         | after production generation            |
| Extended tactical annotation                       | Extended profile                                 | n/a                                 | not executed                        | not_run            | deferred    | no, unless the owner later requests it |

Smoke and standard both reported `Extended tactical release workload` as `not_run`. That optional workload was not claimed as passed.

## 13. Performance and memory measurements

Bounded target-mode sample, corpus `measure-target`, target 400 `ACT` records, block size 2, random roster:

| Workers | Games | ACT | Overshoot | Generate | Verify | Export |        Disk | Parent RSS after |
| ------: | ----: | --: | --------: | -------: | -----: | -----: | ----------: | ---------------: |
|       1 |     2 | 525 |       125 |   4.49 s | 0.64 s | 1.77 s | 1,460,369 B |           300 MB |
|       2 |     2 | 525 |       125 |   3.25 s | 1.56 s | 2.10 s | 1,460,369 B |           456 MB |

Generator workers are Node worker threads, so parent RSS includes worker memory. The 2-worker sample started after the 1-worker sample in the same process. Free physical memory stayed between 2.73 GB and 3.30 GB of 16.85 GB.

Python validation of the 228-record CLI probe: 1.96 s, 116.6 records/s, RSS about 210 MB, tracemalloc peak 594 KB. Streaming ingestion stays bounded by one record plus the current shard checksum, not by corpus size. Generation memory stays bounded by the configured block and worker window.

The two-worker production recommendation is unchanged. The tiny sample did not justify another count.

## 14. Expected dataset composition

From the rating-100 pilot, default roster, rating 100:

- 153.568 player-action records per game
- 96,344 / 153,568 previously imitation-eligible
- 91,660 / 153,568 imitation-eligible after forced-action exclusion
- Ownership-eligible: all authorized natural `ACT` records
- Value-eligible: finished-game `ACT` records only
- Pilot splits: 799 / 105 / 96 games

A 2-million-record corpus is expected to contain about 1.19 million imitation examples. Exact counts must be recounted after generation.

## 15. Updated production runtime and storage estimates

Pilot generation: 1,000 games in 293.13 s with 2 workers. Verification 147.38 s. Export 482.21 s. Canonical storage 33.3 MB. View storage 251 MB.

Target mode writes complete 250-game blocks. At the pilot yield, 52 blocks produce about 1.996 million records, so the run is expected to write 53 blocks, about 13,250 games, unless the live yield differs.

| Stage             | Estimate      |
| ----------------- | ------------- |
| Generation        | about 65 min  |
| Verification      | about 33 min  |
| Export            | about 107 min |
| Canonical storage | about 440 MB  |
| View storage      | about 3.3 GB  |

These are extrapolations from the pilot, not a completed production run. Recount after generation.

## 16. Exact production commands

Do not run the 2-million-record commands until the owner authorizes production generation. Draw a fresh 64-hex seed and keep it only in the restricted corpus manifest. The commands below were syntax-checked on the CLI probe, with a smaller target and output directory.

```text
npm run simulate -- corpus --out C:\Users\aroud\literature-prod\core --player-actions 2000000 --block-size 250 --workers 2 --corpus literature-prod-core --seed <64 hex>
npm run simulate -- corpus --out C:\Users\aroud\literature-prod\core --player-actions 2000000 --block-size 250 --workers 2 --corpus literature-prod-core --seed <64 hex> --resume
npm run simulate -- corpus-status --in C:\Users\aroud\literature-prod\core
npm run simulate -- corpus-verify --in C:\Users\aroud\literature-prod\core --workers 2
npm run simulate -- export-views --in C:\Users\aroud\literature-prod\core --out C:\Users\aroud\literature-prod\core-views --split all
npm run simulate -- corpus-stats --in C:\Users\aroud\literature-prod\core
```

Python ingestion and export verification:

```text
cd ml
uv run python -m literature_ai.data.validate_views C:\Users\aroud\literature-prod\core-views
```

`validate_views` checks schema, checksums, row counts, split isolation, eligibility consistency and action-mask mapping, and prints composition counts.

CLI probe results: generate 2 games / 228 records; resume kept the same counts; verify failures `[]`; export 228 views; Python validation accepted all 228 records.

## 17. Training blocker register

These items do not corrupt the canonical dataset or exported actor inputs. They remain later training work.

| Item                                              | Location                                                                                   | Required later correction                                                                             |
| ------------------------------------------------- | ------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------- |
| Numerical training-inference parity               | `ml/literature_ai/inference/agent.py`, `ml/literature_ai/training/imitation.py`            | Compare trained actor scores with live inference on the same actor inputs                             |
| Partial-memory inference parity                   | `LiteratureAgent.observe` versus `observe_actor_input`                                     | Keep dataset training on TypeScript snapshots; prove live partial-memory play matches those snapshots |
| Zero-filled strategic features and set beliefs    | `observe_actor_input` in `agent.py`; `score_training_view_demonstration` in `imitation.py` | Either keep the documented zero fill or supply authorized features without changing actor inputs      |
| Heuristic disagreement and strategy diversity     | default roster mix; `docs/TRAINING_sam.md`                                                 | Measure held-out policy performance before widening imitation                                         |
| Approved imitation policy selection               | `approvedImitationPolicy`                                                                  | Basic remains conditional                                                                             |
| Feature encoding and batch performance            | `ml/literature_ai/models/embeddings.py`                                                    | Measure training throughput on the production views                                                   |
| Ownership generalization across held-out policies | `docs/TRAINING_sam.md` section 4                                                           | Evaluate ownership on policies withheld from training                                                 |

## 18. MAPPO blocker register

| Item                              | Location                                                  | Required later correction                                           |
| --------------------------------- | --------------------------------------------------------- | ------------------------------------------------------------------- |
| Legacy biased shuffle             | `ml/bridge/engine_server.ts` `tapeFromSeed`               | Deal from the approved generator streams                            |
| Logical clock progression         | `engine_server.ts`; `pettingzoo_env.py` `_advance_system` | Advance the clock from the same deadline rules as the generator     |
| Fresh on-policy rollouts          | `ml/literature_ai/training/rollouts.py`                   | Collect new rollouts from the current policy                        |
| Exact retained memory snapshots   | rollout records store empty `retained_events`             | Reuse the exact retained evidence from the rollout                  |
| Reward and truncated trajectories | `rewards.py`; env truncation flags                        | Keep truncated games censored and separate from terminal rewards    |
| PPO action-ratio compatibility    | stored `old_log_prob` and action masks                    | Use the same candidate order and probabilities as the acting policy |

## 19. Deferred research limitations

- Lower-difficulty truncation improvements
- Difficulty-strength calibration
- Neural V2 belief-based forgetting
- Expanded tactical annotation
- Additional heuristic policies
- Mixed-difficulty production generation

The optional two-hour tactical annotation workload was not run. Phase 5 counterfactual mining was not restarted.

## 20. Final production readiness assessment

| Area                          | Assessment                                                                                               |
| ----------------------------- | -------------------------------------------------------------------------------------------------------- |
| Rating-100 dataset generation | Ready for owner-authorized production generation                                                         |
| Ownership training            | Data path ready; no model trained                                                                        |
| Imitation training            | Data path ready for balanced, cautious and bold after forced-action exclusion; basic remains conditional |
| Value training                | Ready for finished rating-100 games; truncated outcomes stay censored                                    |
| MAPPO                         | Not ready                                                                                                |
| Mixed-difficulty generation   | Not ready                                                                                                |

Mandatory dataset release gates executed in this cleanup passed. Extended tactical annotation remains deferred and was reported as `not_run`. After the production corpus is generated, verify, export and validate that corpus before any training.

**READY FOR RATING-100 PRODUCTION GENERATION**
