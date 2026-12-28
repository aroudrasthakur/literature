# Phase 5 report

Date: 2026-12-28  
Branch: `main`  
Base commit: `35c871f`  
Working tree: uncommitted Stage 5.5 corrections and Stages 5.6 to 5.9

This report completes Phase 5. No model was trained. No production dataset was generated. Nothing was committed or pushed. Experimental tactical estimates are not approved training targets.

The restricted counterfactual architecture from Stages 5.4 and 5.5 is unchanged. The sampler was not redesigned. The 19-minute Stage 5.5 scan was not repeated.

## Review of Stages 5.4 and 5.5

Stage 5.4 left a rating-100 constraint-guided sampler with complete enumeration when feasible, independent brute-force checks on tractable positions, and unsupported continuation for ambiguous private histories.

The Stage 5.5 pilot accepted that sampler and evaluated 16 late positions. Its normal interval treated finished paired differences as one independent sample. That interval is not valid for this design:

- Compatible deals were exhaustively enumerated and equally weighted.
- Continuation replicates on the same deal are not extra ownership samples.
- Candidate and baseline outcomes are paired.
- Sample sizes are small.
- Identical outcomes from a few stochastic replicates do not prove certainty.
- Several candidates can be compared at one position.
- Truncated continuations are censored.

The pilot also evaluated one action and then a continuation policy. `START_DECLARATION` alone is not a complete declaration strategy, and it is not evidence of an intentional sacrifice.

## Stage 5.5 corrections

### Statistical estimator

The V1 estimator is `clustered-paired/1`.

- Worlds are equally weighted. The reported mean is the average of world means.
- Within a world, uncertainty comes from continuation replicates.
- A zero observed replicate variance is replaced by the floor `1/(R+1)`.
- Intervals use a Student-t critical value.
- Multiple candidates use a Bonferroni correction.
- Candidates are predeclared from authorized information. The evaluator does not select the best candidate after seeing outcomes.
- A comparison with fewer than 8 finished pairs is inconclusive.
- Truncation above 20 percent is inconclusive.
- When some pairs are truncated, world-equal censoring bounds treat each truncated difference as able to move by 1. Those bounds are then widened by the continuation uncertainty.
- The practical margin remains 2 percentage points. A lower bound above `+0.02` is `supported`. An upper bound below `-0.02` is `harmful`. Any other interval is `ambiguous`.

Censoring bounds were checked against independently constructed known-answer fixtures, including unequal finished counts across worlds.

The 16 stored pilot positions were re-evaluated with `clustered-paired/1`. The 19-minute scan was not repeated. Balanced classifications on those stored comparisons: 0 supported, 5 harmful, 8 ambiguous, 2 inconclusive. One previously harmful declaration comparison became ambiguous because the clustered interval crossed the margin.

### Strategic sacrifice validation

Single-action evaluation and declaration-plan evaluation are separate scopes.

A declaration plan applies `START_DECLARATION`, then an authorized set choice, then an authorized assignment. Set choice and assignment use only the actor observation, memory and beliefs. Sampled hidden ownership is not consulted.

Authored fixtures were built from `initializeGame` and legal engine transitions:

| Fixture                                    | Result                                                                                                     |
| ------------------------------------------ | ---------------------------------------------------------------------------------------------------------- |
| Beneficial alternative                     | A correct declaration plan scores the set                                                                  |
| Harmful alternative                        | A request compared with a correct declaration is not labelled supported                                    |
| Neutral alternative                        | Two opening requests can be compared                                                                       |
| Immediately losing declaration             | A wrong match-point declaration ends the game for the opponents                                            |
| Needless sacrifice                         | An incorrect declaration awards the opponents a point and is not forced to `supported`                     |
| Potentially beneficial strategic sacrifice | An incorrect declaration can empty the declarer and give a teammate the turn; no supported label is forced |
| Sacrifice the teammate cannot exploit      | The selected teammate has no complete set to declare                                                       |

Under the current rules, an incorrect declaration does not hand the turn to a teammate while the declarer still has cards. A legal hand-over occurs only when the declaration empties the declarer. `START_DECLARATION` alone does not complete a sacrifice.

Some fixture information-set samples still hit the sampler time budget. Those cases keep the engine outcome and do not invent a classification.

### Performance

Validated information sets are reused by authorized key and sampler budget. Hidden deals are not cache keys.

The cheap authorized filter compiles constraints and skips ratings below 100 before enumeration. Compile time on the measured late positions was 3 ms. Enumeration plus one reuse of those positions took 1,010 ms. Rating-below-100 skips avoided 8 enumerations. The cache recorded 8 hits and 24 misses on the repeated sample.

The filter does not skip enumeration merely because a public vote or incorrect declaration appears in history. Those positions remain subject to the sampler's continuation check.

An assignment timeout by the acting seat no longer fails constraint compilation. The timeout submits no private assignment, so none is invented.

## Stage 5.6: tactical sidecar

Restricted estimates use `literature-tactical/1`. Each row records the decision, concept, baseline and candidate, evaluation scope, conditioning regime, world count and weights, continuation policy, replicate counts, outcome estimate, uncertainty bounds, truncation, classification, estimator version, and lineage.

`literature-dataset/2` is unchanged. Experimental pilot and evaluation rows stay out of approved training targets. Unsupported, inconclusive, ambiguous, experimental and `actual_state` rows are not policy targets. Tactical estimates are not actor inputs.

## Stage 5.7: holdout and isolation

The tactical holdout uses corpus `tactical-holdout` and authored deals. Holdout games receive split `tactical_holdout`. A branch of a holdout game keeps the holdout corpus, deal group and split.

Checks covered:

- deal-group isolation
- rotation-invariant fingerprint isolation
- branch and ancestor isolation
- holdout exclusion from training loaders
- privileged-action exclusion
- actual-state estimate exclusion
- forgotten-information isolation
- the previously specified planted-leak tests, plus a planted `tacticalEstimate` field

## Stage 5.8: evaluations

Smoke and standard dataset profiles were run with bounded tactical budgets. Production-scale annotation was not run. The extended tactical profile is designed only: 40 games, 40 positions, 64 worlds, 4 replicates.

Dataset evaluations use the public eval seed `00` repeated 32 times. Tactical games use corpus `test`, Balanced seats, and no waiting or overrun.

### Smoke

Dataset smoke passed in 484.6 s. Tactical smoke took 124.7 s.

| Item                                           | Value                                                         |
| ---------------------------------------------- | ------------------------------------------------------------- |
| Games / positions                              | 4 / 4                                                         |
| Worlds / replicates / transitions              | 64 / 2 / 60                                                   |
| Experimental rows                              | 3                                                             |
| Supported / harmful / ambiguous / inconclusive | 0 / 0 / 1 / 2                                                 |
| Unsupported scan outcomes                      | 6, all search-time budget                                     |
| Concepts seen                                  | opponent collection, teammate opportunity, possible sacrifice |

The two inconclusive rows had 2 worlds. One had only 4 finished pairs. The other truncated every pair under the 60-transition limit.

### Standard

Dataset standard passed in 1,861.3 s. Tactical standard took 256.7 s.

| Item                                           | Value                                                                          |
| ---------------------------------------------- | ------------------------------------------------------------------------------ |
| Games / positions                              | 8 / 8                                                                          |
| Worlds / replicates / transitions              | 64 / 2 / 80                                                                    |
| Experimental rows                              | 6                                                                              |
| Supported / harmful / ambiguous / inconclusive | 0 / 0 / 1 / 5                                                                  |
| Unsupported scan outcomes                      | 9 search-time, 7 solution-budget, 2 no authorized alternative                  |
| Concepts seen                                  | opponent collection, teammate opportunity, possible sacrifice, opponent threat |

Five inconclusive rows had too few finished pairs or complete truncation under the bounded transition limit. No experimental row was marked as a policy target.

### Other reported checks

- Replay determinism and worker-count determinism passed on both profiles.
- Planted leaks, including the tactical-estimate leak, were caught.
- Holdout split assignment passed.
- Storage remains the existing `literature-dataset/2` tables. Tactical rows were written only to evaluation reports.

## Stage 5.9: documentation

Updated documents: [DATASET.md](../docs/DATASET.md), [DATA_GENERATOR.md](../docs/DATA_GENERATOR.md), [DATASET_EVALS.md](../docs/DATASET_EVALS.md), [TRAINING_sam.md](../docs/TRAINING_sam.md), and the [simulator README](../packages/simulator/README.md).

`docs/DATASET_CONTRACT.md` and the shared `docs/TRAINING.md` were not changed.

## Supported V1 regimes and limitations

Restricted V1 tactical evaluation accepts:

- rating 100 only
- opening-deal sampling
- selected positions whose enumeration completed
- continuation only when the private history is `none` or `determined`
- exhaustive evaluation of 1 to 64 compatible deals

These remain unsupported or inconclusive for counterfactual tactical labels:

- rating below 100
- incomplete enumeration
- ambiguous private histories, including most incorrect declarations and unseen ballots
- positions with more than 64 compatible deals
- early and middle positions that exceed the enumeration budget
- declaration plans that cannot be completed from authorized information

Missing natural coverage in the bounded smoke and standard scans:

- immediately losing declarations
- supported sacrifices
- positive `supported` classifications
- game-winning declaration labels as approved targets

Those gaps are reported. No position was manufactured to fill them. Authored fixtures remain correctness tests, not training examples.

The uniform feasible-deal distribution is not a behavioural posterior. Detector hits remain mining hints. Balanced continuation results are conditional on that policy. Victories against `random-legal` are not evidence of optimal play.

## Phase 6 blockers and outstanding work

The unresolved production dataset contract remains a Phase 6 blocker. Training still cannot consume `literature-dataset/2` until the dataset and training owners agree that contract.

Lower-rating truncation and difficulty calibration remain outstanding. They must be resolved or explicitly qualified before production mixed-difficulty generation.

Phase 6 still owns the extended evaluation profile, the 1,000-game pilot, and any production annotation.

## Tests

| Command                         | Result     |
| ------------------------------- | ---------- |
| Simulator typecheck             | Passed     |
| Dataset-eval typecheck          | Passed     |
| Simulator tests                 | 184 passed |
| Dataset-eval tests              | 15 passed  |
| Dataset smoke                   | Passed     |
| Dataset standard                | Passed     |
| ESLint on changed Phase 5 files | Passed     |

Nothing was committed or pushed.
