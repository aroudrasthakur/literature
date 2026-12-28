# Pre-Phase 6 readiness report

Date: 2026-12-28  
Branch: `main`  
Base commit: `3b2525a`  
Working tree: uncommitted pre-Phase 6 corrections and the approved `/2` training intake

This report stops before Phase 6. No model was trained. No production dataset was generated. Nothing was committed or pushed. The information-set sampler was not redesigned. The 19-minute Stage 5.5 mining scan was not repeated, because mining, sampling and continuation were unchanged.

## 1. Baseline repository state

The repository was already on `main` at `3b2525a`, matching `origin/main`. The working tree was clean. Phase 5 is complete with documented limitations.

Baseline results recorded before code changes:

| Command                       | Result                                                     |
| ----------------------------- | ---------------------------------------------------------- |
| Game-engine typecheck         | Passed                                                     |
| Simulator typecheck           | Passed                                                     |
| Dataset-eval typecheck        | Passed                                                     |
| Game-engine fast tests        | 218 passed                                                 |
| Simulator tests               | 184 passed                                                 |
| Dataset-eval tests            | 15 passed                                                  |
| Python tests                  | 161 passed                                                 |
| ESLint                        | Passed                                                     |
| Prettier `--end-of-line auto` | Passed                                                     |
| Dataset smoke                 | Passed in 484.6 s, reused from Phase 5 on the same commit  |
| Dataset standard              | Passed in 1861.3 s, reused from Phase 5 on the same commit |

Reuse of the Phase 5 smoke and standard reports was valid only for the baseline. Those profiles were rerun after the estimator and leak-check changes.

## 2. Confirmed defects and root causes

### Statistical correctness

`clustered-paired/1` accepted invalid paired differences. A NaN sample produced a null mean and an `ambiguous` classification. A difference of `2` produced a mean of `2`, an interval outside `[-1, 1]`, and a `supported` label.

Valid win-probability samples could also produce Student-t intervals outside `[-1, 1]`. One eight-replicate world of all `+1` differences produced a statistical interval of about `[0.721, 1.279]`.

Root cause: the estimator did not validate numerical inputs, and it reported the unbounded t-interval without intersecting the known outcome support.

The estimator was not replaced. After validation, the statistical interval is still computed. Reported bounds are then intersected with `[-1, 1]`. Invalid inputs are rejected rather than clipped into a classification.

### Dataset contract

The simulator writes `literature-dataset/2`. Python training still expects schema version 1. Investigation confirmed this in code, not only in documentation:

- `packages/simulator/src/record/schema.ts` accepts only `literature-dataset/2`.
- `ml/literature_ai/data/schema.py` accepts only integer schema version 1.
- A payload with `schemaVersion: "literature-dataset/2"` fails in Python with `ValueError` from `int()`.
- Python event types reject `own_ballot` and `own_declaration`.
- Python observations expect an engine `PlayerObservation`, not the ego-relative actor input.

A silent conversion from `/2` to version 1 would drop remaining time, private events, partial-memory snapshots, deal-group isolation, censored truncation and memory versions. That conversion is refused.

### Already resolved before this work

These Phase 5 items were already in place and were not reimplemented:

- Clustered world-equal weighting and paired comparisons
- Declaration-plan evaluation from authorized information
- Tactical sidecar schema and experimental-target rejection
- Tactical holdout split and training-loader exclusion
- Planted `tacticalEstimate` leak
- Assignment-timeout constraint compilation

## 3. Files changed

Modified:

- `packages/simulator/src/scenarios/stats.ts`
- `packages/simulator/src/scenarios/sidecar.ts`
- `packages/simulator/src/loader/training.ts`
- `packages/simulator/src/index.ts`
- `packages/simulator/tests/stats.test.ts`
- `packages/simulator/tests/tactical.test.ts`
- `packages/simulator/tests/loader.test.ts`
- `evals/dataset/checks/leaks.ts`
- `docs/DATASET.md`
- `docs/DATA_GENERATOR.md`
- `docs/DATASET_EVALS.md`
- `docs/TRAINING_sam.md`
- `packages/simulator/README.md`

Added:

- `packages/simulator/src/loader/compat.ts`
- `packages/simulator/tests/compat.test.ts`
- `packages/simulator/benchmark-stats-coverage.ts`
- `benchmark/pre-phase-6-stats-coverage.json`
- `evals/dataset/findings/pre-phase-6-contract.md`
- `benchmark/pre-phase-6-report.md`

Unchanged by design: `docs/DATASET_CONTRACT.md`, `docs/TRAINING.md`, `docs/AI.md`, Python loaders, Python memory, Convex, frontend, and game rules.

## 4. Dataset compatibility matrix

The full matrix is in [evals/dataset/findings/pre-phase-6-contract.md](../evals/dataset/findings/pre-phase-6-contract.md).

Canonical simulator contract: the seven `literature-dataset/2` tables. Histories stay in `public_events` and `seat_events`. Decisions store retained indices.

Adapter: `literature-training-view/2` reconstructs actor inputs and targets from those tables. It does not write a second dataset format and does not repeat complete histories on every decision.

Python schema version 1 remains the training intake until the owners agree a contract change. The adapter refuses to emit version 1 records.

| Topic                                                                            | Status                                               |
| -------------------------------------------------------------------------------- | ---------------------------------------------------- |
| Card and seat identifiers                                                        | Compatible                                           |
| Schema version, tables, observation shape, event shapes                          | Incompatible without an approved contract change     |
| Private events, partial memory, remaining time, truncation, deal groups, holdout | Cannot be carried into schema version 1 without loss |
| Tactical sidecar                                                                 | Must stay out of actor inputs and approved targets   |

## 5. Statistical estimator corrections

`clustered-paired/1` still:

- weights exhaustively enumerated worlds equally
- treats continuation replicates as within-world noise
- pairs candidate and baseline outcomes
- uses a zero-variance floor of `1/(R+1)`
- uses Student-t intervals and a Bonferroni correction
- keeps the 2-percentage-point practical margin
- treats truncation above 20 percent, or fewer than 8 finished pairs, as inconclusive
- distinguishes censoring bounds from statistical intervals

Corrections:

- Reject non-finite, non-integer and out-of-range inputs.
- Reject paired differences outside `[-1, 1]`.
- Compute the statistical interval first.
- Intersect reported bounds with `[-1, 1]`.
- Keep the unconstrained statistical interval on the estimate for inspection.
- Reject sidecar rows whose reported interval leaves the support.

Zero-variance justification: identical outcomes from a few stochastic replicates do not identify a zero continuation variance. The floor `1/(R+1)` is a conservative stand-in. It is not a calibrated coverage guarantee.

Fixed-seed coverage experiment, 400 trials, 4 worlds, 4 replicates, Bernoulli paired differences. Seeds were chosen before the run and were not tuned.

| True mean | Seed     | Coverage | Supported rate | Harmful rate | False-positive rate |
| --------- | -------- | -------- | -------------- | ------------ | ------------------- |
| 0         | 20261228 | 0.950    | 0.025          | 0.025        | 0.050               |
| 0.5       | 20261229 | 0.940    | 0.485          | 0            | —                   |
| -0.5      | 20261230 | 0.923    | 0              | 0.445        | —                   |

These figures are empirical. They do not establish calibrated 95 percent coverage for every tactical design.

## 6. New tests and their purpose

- `packages/simulator/tests/stats.test.ts`: the 20 required statistical cases, including invalid inputs, support intersection, reversal symmetry and deterministic regeneration.
- `packages/simulator/tests/compat.test.ts`: version 2 acceptance, unsupported versions, reconstruction, complete and partial memory, truncation, holdout exclusion and privileged-field exclusion, using real generated records.
- Sidecar tests: ambiguous, authored-fixture and out-of-support policy-target rejection.
- Planted leaks: experimental tactical target, actual-state estimate, privileged detector result, and a holdout split marker on an actor row.
- Loader test: training examples now include `decisionId` as a join key, not as an actor feature.

## 7. Before-and-after test results

| Command                       | Before                   | After      |
| ----------------------------- | ------------------------ | ---------- |
| Game-engine fast tests        | 218 passed               | 218 passed |
| Simulator tests               | 184 passed               | 208 passed |
| Dataset-eval tests            | 15 passed                | 15 passed  |
| Python tests                  | 161 passed               | 161 passed |
| Simulator typecheck           | Passed                   | Passed     |
| Dataset-eval typecheck        | Passed                   | Passed     |
| ESLint                        | Passed                   | Passed     |
| Prettier `--end-of-line auto` | Passed                   | Passed     |
| Python ruff                   | Not in the Node baseline | Passed     |

## 8. Regression results

| Check                                           | Result                                                     |
| ----------------------------------------------- | ---------------------------------------------------------- |
| Dataset smoke                                   | Passed in 434.4 s                                          |
| Dataset standard                                | Passed in 2967.2 s                                         |
| Replay determinism                              | Passed on smoke, standard, and 8 rating-100 Balanced games |
| Worker-count determinism                        | Passed on smoke and standard                               |
| Actor-input isolation                           | Passed                                                     |
| Tactical holdout isolation                      | Passed                                                     |
| Planted leaks, including the new tactical leaks | Passed                                                     |
| Schema compatibility tests                      | Passed                                                     |
| Rating-100 behavioral regression                | 8 of 8 Balanced games replayed to the same final hash      |

Smoke tactical classifications: 0 supported, 0 harmful, 1 ambiguous, 2 inconclusive, 6 unsupported.  
Standard tactical classifications: 0 supported, 0 harmful, 1 ambiguous, 5 inconclusive, 18 unsupported.

No experimental row was marked as a policy target. The 19-minute mining scan was not repeated. Smoke and standard tactical checks were rerun because reported intervals and planted leaks changed.

## 9. Remaining limitations

Phase 4 bounded review, 4 Balanced games each:

| Rating | Finished | Truncated | Crashed | Elapsed |
| ------ | -------- | --------- | ------- | ------- |
| 40     | 3        | 1         | 0       | 14.9 s  |
| 99     | 4        | 0         | 0       | 11.5 s  |
| 100    | 4        | 0         | 0       | 1.5 s   |

| Issue                                 | Classification                                                         | Status                   |
| ------------------------------------- | ---------------------------------------------------------------------- | ------------------------ |
| Lower-rating truncation               | Performance and generation limitation; truncated games remain censored | Deferred to Phase 6      |
| Difficulty-strength calibration       | Unvalidated experimental behavior                                      | Deferred to Phase 6      |
| Memory retention differences          | Expected consequence of weaker memory                                  | Deferred to Phase 6      |
| Rating-99 overhead                    | Performance limitation, not a correctness defect                       | Deferred to Phase 6      |
| Experimental initial-hand prior       | Kept; Phase 4 log-loss difference was negligible                       | Approved: keep           |
| Mixed-difficulty roster behavior      | Existing tests still finish or truncate without crashing               | Deferred to Phase 6      |
| Unsupported tactical sampling regimes | Documented Phase 5 limitation                                          | Deferred to Phase 6      |
| Production dataset contract           | Training consumes `literature-training-view/2`                         | Approved and implemented |

No confirmed Phase 4 correctness defect was found in this bounded review. Memory formulas, capacities, heuristic weights and forgetting factors were not retuned.

## 10. Architectural decisions requiring owner approval

The owner approved d1 through d6 on 2026-12-28.

1. Adopt `literature-dataset/2` and `literature-training-view/2` as the training intake, replacing Python schema version 1. **Approved and implemented.**
2. Extend Python event types to accept `own_ballot` and `own_declaration`. **Approved and implemented.**
3. Training consumes ego-relative actor inputs from the TypeScript loader. Python does not reimplement projection or memory. **Approved and implemented.**
4. Change split isolation in the shared training contract from `gameId` to `dealGroupId`. **Approved and implemented.**
5. Carry censored truncated outcomes into training examples. **Approved and implemented.**
6. Keep the experimental initial-hand prior. **Approved.**

## 11. Remaining Phase 6 blockers

- Production dataset generation has not started. **Deferred until a generated dataset is requested.**
- Lower-rating truncation and difficulty calibration must be resolved or explicitly qualified before production mixed-difficulty generation. **Deferred to Phase 6.**
- Extended tactical evaluation, the 1,000-game pilot and production annotation remain Phase 6 work. **Deferred to Phase 6.**

## 12. Recommended next steps

1. Keep rating-100 evaluation and bounded tactical work on the current simulator tables.
2. Do not generate the production dataset or train a model until that work is requested.
3. In Phase 6, measure lower-rating truncation and difficulty strength without retuning formulas in advance.

## 13. Approved intake implementation

After the owner approved d1 through d6, training intake was changed to `literature-training-view/2`. Python loaders now consume ego-relative actor inputs, accept `own_ballot` and `own_declaration`, require `dealGroupId` isolation, and keep truncated outcomes `censored`. The experimental initial-hand prior remains enabled. Silent conversion to schema version 1 is still refused.

A two-game export produced 587 views. Python loaded every view, including private events, and matched every recorded action to the ego-relative legal mask. A truncated export produced 19 views, all `censored`.

## Conclusion

**READY FOR PHASE 6 EVALUATION WORK**

Simulator correctness, information isolation, estimator validation and the smoke and standard evaluations passed. The approved `/2` training intake is in place. Phase 6 evaluation work can proceed on rating-100 data. Production dataset generation and model training have not started.
