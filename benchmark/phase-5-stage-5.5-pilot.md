# Phase 5 stages 5.4 validation and 5.5 pilot

Date: 2026-12-27  
Branch: `feat/training-data`  
Base commit: `348dcfcf02c14cd78cc1e9e9986ec42ea2bf9d42`  
Working tree: uncommitted Phase 4 repairs and Phase 5 stages 5.1 to 5.5 pilot

This report stops before Stage 5.6. No model was trained. No production dataset was generated. Pilot estimates are experimental and are not training labels.

## Remaining Stage 5.4 validation

The constraint-guided sampler was left in place. The remaining checks used authored fixtures and independent references.

Authored fixtures covered:

- a correct declaration, with a determined assignment reconstructed for the declaring seat
- an incorrect declaration caused by a wrong teammate assignment, left ambiguous
- an incorrect declaration involving opponent ownership, left ambiguous
- an assignment timeout, with no invented private assignment
- unseen vote ballots, left ambiguous
- a public random vote outcome
- an unambiguous correct declaration
- an endgame declaration after one team was emptied by legal requests
- the actor's own declaration assignment
- sampled opponent-memory reconstruction from a unique private history

Complete enumerated sets were compared with an independent brute-force reference on three tractable problems:

| Problem                                          | Result  |
| ------------------------------------------------ | ------- |
| Balanced game 4, last decision                   | matched |
| Cautious game 4, last decision                   | matched |
| Authored late position after legal card movement | matched |

The independent reference uses the actor hand, first successful requests, failed requests before the first move, and empty-seat exclusions for cards still in play. It does not call the constraint compiler.

Uniform selection from a complete enumerated set is deterministic for a fixed seed. The same seed produced the same worlds, and every selected world belonged to the retained set. The selected indices matched an independent replay of the deal stream.

Clock fields on `selection_opened`, `assignment_started`, `voting_status`, and `selection_cancelled` are ignored by replay matching and by the authorized key. Shifting those fields left the authorized key, compatible-deal count, replayed phase, card counts, legal-action kind, and actor hand unchanged. Live engine deadlines still govern the original game.

Ambiguous private histories remain unsupported for continuation. Incorrect declarations and unseen ballots stay in that class.

## Supported-regime definitions

Restricted V1 tactical evaluation accepts:

- rating 100 only
- opening-deal sampling
- selected positions whose enumeration completed
- continuation only when the private history is `none` or `determined`

These remain ineligible for counterfactual tactical labels:

- rating below 100
- incomplete enumeration
- ambiguous private histories
- early and middle positions that exceed the enumeration budget

Those positions may still be used for ordinary authorized gameplay training.

Possible later improvements, not implemented here: Markov chain Monte Carlo over deals, sequential importance sampling, and additional constraint solvers.

## Counterfactual evaluation implementation

`evaluateCounterfactual` replays each compatible deal from authorized memory, applies one legal action, then continues with a recorded policy. The evaluation scope is a single action followed by that policy. A later declaration is completed by the continuation policy.

Compatible deals are weighted equally. When the retained set has at most 64 deals, every deal is evaluated. The pilot did not redraw a small set to reach a sample count.

Heuristic continuations are stochastic. Uncertainty comes from continuation replicates. Because every compatible world was evaluated, sampling uncertainty is reported as absent. Truncated rollouts are censored. An incorrect declaration after the evaluated decision is applied by the engine.

Seat memories are rebuilt from the sampled deal. Unique private events are restored. Original hidden ballots and assignments are not copied. An ambiguous historical declaration keeps the position unsupported.

## Predeclared pilot budget

| Item                    | Value                                                       |
| ----------------------- | ----------------------------------------------------------- |
| Positions               | at most 16                                                  |
| World budget            | exhaustive, 1 to 64 deals                                   |
| Alternatives            | original action plus at most 2                              |
| Replicates              | 4 when worlds <= 8, otherwise 2                             |
| Transition limit        | 200 from the decision                                       |
| Primary continuation    | Balanced                                                    |
| Robustness continuation | Cautious on the first 4 positions                           |
| Practical margin        | 2 percentage points                                         |
| Insufficient evidence   | fewer than 8 finished pairs, or truncation above 20 percent |

The scan used the public test seed, Balanced and Cautious games 0 to 11, and the last six mined decisions of each game. Supported means sampler `ok`, continuation supported, and a retained set of 1 to 64 deals. 55 such positions were found. Selection preferred one position per game and policy, then filled remaining slots from the same late games.

## Scenario coverage

| Concept                        | Supported position found                 |
| ------------------------------ | ---------------------------------------- |
| Ordinary request               | yes                                      |
| Dangerous opponent request     | yes, using the `opponent_threat` hint    |
| Teammate opportunity           | yes                                      |
| Potential strategic sacrifice  | yes, using the `possible_sacrifice` hint |
| Game-winning declaration       | yes                                      |
| Immediately losing declaration | no supported position in the scan        |

The immediately losing declaration gap is reported as missing coverage. No position was manufactured to fill it.

Several selected positions had no bounded alternative: endgame initiation, volunteering, set selection with one eligible set, and a declaration assignment whose owner swap was illegal. Those positions were evaluated for the original action only.

## Example action comparisons

All figures below are Balanced continuation estimates on matching worlds. They are experimental.

Balanced game 0, step 143, actor B3, 4 worlds, original request `C:4` from A3:

- alternative request `C:2` from A3: mean difference 0, classified ambiguous
- `START_DECLARATION`: mean difference -0.3125, interval about -0.547 to -0.078, classified harmful

Balanced game 2, step 111, actor A3, 55 worlds, original `START_DECLARATION` with the actor's team on 4 points:

- alternative request `D:5` from B1: mean difference -0.182, interval about -0.254 to -0.109, classified harmful

Cautious game 11, step 115, actor B2, 60 worlds, original request `S:9` from A2:

- `START_DECLARATION`: mean difference -0.383, classified harmful
- request `S:9` from A1: mean difference -0.467, classified harmful

Cautious game 4, step 117 had only 1 world and 4 finished pairs, so both comparisons were inconclusive.

No action is labelled globally optimal.

## Statistical methodology

Each compatible deal is evaluated once per action and replicate. Deals are equally weighted. Paired differences are candidate win minus baseline win for the acting team.

When truncation is absent, the 95 percent normal interval on the finished paired differences is compared with the 2 percentage-point margin. A lower bound above +0.02 is `supported`. An upper bound below -0.02 is `harmful`. An interval that overlaps the margin is `ambiguous`.

When truncation is present, conservative bounds treat each truncated pair as able to move the mean by 1. If those bounds cannot clear the margin, or if truncation exceeds 20 percent, the comparison is inconclusive.

A comparison with fewer than 8 finished pairs is inconclusive. Actual-state continuation was not used for these classifications.

Balanced classifications on the 16 positions: 0 supported, 9 harmful, 4 ambiguous, 2 inconclusive. Cautious robustness on the first 4 positions: 0 supported, 3 harmful, 2 ambiguous, 2 inconclusive.

## Runtime measurements

| Measurement                             | Value        |
| --------------------------------------- | ------------ |
| Scan time                               | 1,102,801 ms |
| Selected-position sampling time         | 11,472 ms    |
| Selected-position validation time       | 25,316 ms    |
| Candidate-action evaluation time        | 8,352 ms     |
| Unique worlds across selected positions | 223          |
| Balanced continuations                  | 1,060        |
| Truncated Balanced continuations        | 0            |

The scan dominates runtime because each late position is enumerated and verified before selection. Evaluation of a retained late set is comparatively cheap.

## Known policy biases

Balanced and Cautious break ties with random draws, so continuation outcomes are stochastic even on a fixed deal.

Several harmful classifications compare a recorded request with `START_DECLARATION`. Under Balanced continuation, starting a declaration from those late request positions reduced the acting team's win rate. That result is conditional on the Balanced continuation configuration. Cautious checks on the first positions agreed on the declaration comparisons that had enough pairs, and they remain a robustness check rather than a general ranking.

The uniform feasible-deal distribution is not a behavioural posterior. Detector hits remain mining hints.

## Unsupported tactical concepts

- Immediately losing declarations, because the scan found no supported position in which the opponents already had four points and a declaration was the recorded action.
- Full declaration strategies, because the pilot evaluates one action and then a policy.
- Opening, early, and middle counterfactual labels, because those regimes are outside this restricted pilot.
- Ambiguous private histories, including incorrect declarations and most votes.
- Positions with more than 64 compatible deals, which exceeded the predeclared pilot world budget.

## Recommendations before full Stage 5.5

1. Keep unsupported and inconclusive positions out of any tactical label set.
2. Require a minimum of 8 finished paired continuations, which excludes single-world positions under the current replicate rule unless more replicates are added.
3. Search a wider natural sample for immediately losing declarations before treating that concept as covered.
4. Prefer one decision per game when building a larger pilot, so consecutive late steps do not dominate the comparison set.
5. Record Balanced and Cautious separately. Do not treat a Balanced harmful or supported estimate as policy-independent.
6. Keep actual-state evaluations diagnostic only.
7. Do not add these pilot estimates to a production training dataset.

Stage 5.6 has not started.

## Tests

| Command                                   | Result     |
| ----------------------------------------- | ---------- |
| Simulator typecheck                       | Passed     |
| Simulator tests                           | 158 passed |
| Dataset-eval tests                        | 15 passed  |
| ESLint on changed sampler and pilot files | Passed     |

Nothing was committed or pushed.
