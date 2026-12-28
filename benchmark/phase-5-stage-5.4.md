# Phase 5 stage 5.4 review

Date: 2026-12-27  
Branch: `feat/training-data`  
Base commit: `348dcfcf02c14cd78cc1e9e9986ec42ea2bf9d42`  
Working tree: uncommitted Phase 4 repairs and Phase 5 stages 5.1 to 5.4

This report stops before statistical counterfactual evaluation. No tactical labels were generated. Stage 5.5 has not started.

## Final sampler architecture

The sampler conditions only on the acting player's rating-100 memory and current observation.

The target distribution is uniform over initial deals consistent with that authorized history. It is not a behavioural posterior.

Opening positions deal the other 45 cards uniformly. The compatible opening count is `45! / (9!)^5`.

Later positions compile authorized history into initial-owner constraints, propagate those constraints, and search with most-constrained-card order and capacity-aware forward checking. A finished search is a complete enumeration. A search that hits its node, time, or solution budget returns `inconclusive` and discards partial solutions.

Each emitted deal is checked once by engine replay. The replay uses public events and the actor's own private events. Other players' private commands are replaced by any legal command that reproduces the public consequence. Finding one such command proves feasibility. It is not a probability over private histories.

When the enumerated set has at most 256 deals, the full set is retained with equal weight `1/N`. Larger complete sets are sampled uniformly from the enumerated list. The opening set is not retained in full.

## Files changed

- `packages/simulator/src/scenarios/constraints.ts`
- `packages/simulator/src/scenarios/search.ts`
- `packages/simulator/src/scenarios/verify.ts`
- `packages/simulator/src/scenarios/information.ts`
- `packages/simulator/src/index.ts`
- `packages/simulator/tests/sampler.test.ts`
- `packages/simulator/benchmark-sampler.ts`
- `benchmark/phase-5-stage-5.4-coverage.json`
- `benchmark/phase-5-stage-5.4.md`

## Constraint correctness

Hard exclusions come from the rules and from events the actor was allowed to see. Belief chances are not used as impossibility proofs.

Compiled constraints:

- actor initial hand and current hand
- nine cards per seat
- first successful request fixes the initial owner
- a failed request before that move excludes the target
- request legality, including the witness-card disjunction
- public set locks, volunteers, and declaration outcomes
- the actor's own declaration assignments

A deal that moves a publicly requested card to the wrong initial owner is rejected. The original deal of a checked natural position is accepted.

Declaration clock fields are public, but they record when an action happened. Replay matching ignores those clock fields and requires the same public outcome and card-count changes.

## Soundness and completeness

On the last decision of Balanced game 4, an independent brute-force search over the cards left unknown by the actor hand and first successful requests matched the sampler's enumerated set exactly. The brute-force check took 106 s in the sampler test run.

A completed search is accepted only together with that independent check. Compiler agreement with itself is not treated as proof.

## Private-history treatment

Feasible deals and feasible private histories are reported separately.

- A correct declaration by another player determines that player's assignment from the sampled deal.
- An incorrect declaration, or a vote whose voter is not unique, leaves more than one compatible private history.
- The sampler does not pick one of those histories and call the choice a marginalization.
- Other seats' reconstructed memory receives the sampled initial hand and the public history. Original hidden ballots and assignments are not copied.
- Continuation is marked unsupported when the private history is ambiguous.

## Hidden-information isolation

The sampler input is the actor observation and authorized memory. The authorized key is built from those inputs only. Two identical authorized inputs produced the same key and the same compatible-deal count. Reconstructed hidden hands are absent from the actor observation.

## Statistical validation

Opening uniformity was checked separately from enumeration. Five seeds drew 400 opening deals each. The frequency that one non-actor seat held a chosen unseen card was 0.205, 0.210, 0.215, 0.2175, and 0.175. The deal probability is `9/45 = 0.2`. With 400 draws, four standard errors are about 0.08, so the acceptance band is 0.12 to 0.28. All five seeds fell inside that band.

These sampling checks are recorded in the coverage benchmark. The unit tests stay deterministic: opening validity, exact enumeration, budget exhaustion, and request rejection.

The old effective-sample-size field is gone. Enumeration reports the compatible-deal count, retained worlds, and equal world weights.

## Performance

Default budgets: 1,000,000 nodes, 8,000 ms, 20,000 solutions.

| Position                       | Result       | Search   | Verify     |
| ------------------------------ | ------------ | -------- | ---------- |
| Opening, 24 samples            | ok           | 0 ms     | about 4 ms |
| Balanced game 4, last decision | 24 deals     | 47 ms    | 306 ms     |
| Balanced game 2, last decision | 55 deals     | 2,220 ms | 4,450 ms   |
| Balanced game 3, last decision | inconclusive | 8,001 ms | 0 ms       |

Peak heap on the coverage run was about 178 MB. The largest completed search used 9,338 nodes. The largest observed search used 62,261 nodes before the solution budget stopped an early position.

## Natural scenario support

The coverage run used the public test seed, games 0 to 5, Balanced and Cautious, and four decisions per game: opening, early, middle, and late. 48 positions.

| Stage   | Supported | Inconclusive |
| ------- | --------- | ------------ |
| Opening | 12 / 12   | 0            |
| Early   | 0 / 12    | 12           |
| Middle  | 0 / 12    | 12           |
| Late    | 9 / 12    | 3            |

Supported means the sampler returned `ok`. Early and middle positions exceeded the enumeration budget. The sampled natural decisions were questions, one set selection, and late assignments. They did not include a voting phase or an endgame assignment. Positive detector hits in the sample were `possible_sacrifice`, `opponent_collection`, `teammate_opportunity`, and `opponent_threat`.

Of the 9 supported late positions, 3 had ambiguous private histories, so continuation was unsupported there.

## Previously failed late positions

- Balanced game 2, step 113: previously failed. Now enumerates 55 deals.
- Balanced game 4, step 131: previously took 54.9 s for 8 samples. Now enumerates 24 deals in under 1 s including verification.

## Remaining unsupported cases

- Rating below 100.
- Early and middle natural positions whose information sets exceed the enumeration budget.
- Late positions that exceed the 8 s search budget.
- Continuation from a position with an ambiguous private history.
- Natural voting and endgame positions, which this coverage sample did not reach.
- Incorrect declarations and assignment timeouts, which this natural sample did not contain.

Authored checks cover a changed public request result. They do not replace the missing natural voting and endgame coverage.

## Revised counterfactual budget

A usable tactical position must return `ok` and `continuationSupported`. On this probe that was every opening decision and 6 of 12 late assignments. Early and middle decisions were not usable.

When the compatible set has at most 256 deals, the later evaluator should score every deal once. It should not redraw the same small set. Opening estimates still need samples, because the opening set is too large to retain.

Until early and middle positions are supported, a general tactical dataset cannot be budgeted from late enumeration times alone.

## Stage 5.5

The remaining authored checks, independent enumeration comparisons, uniform-selection test, and clock-field test are recorded in `benchmark/phase-5-stage-5.5-pilot.md`. A restricted counterfactual pilot then ran on 16 supported late positions. That pilot stops before Stage 5.6.

## Tests

| Command                 | Result     |
| ----------------------- | ---------- |
| Simulator typecheck     | Passed     |
| Simulator tests         | 145 passed |
| Dataset-eval tests      | 15 passed  |
| ESLint on sampler files | Passed     |

Nothing was committed or pushed.
