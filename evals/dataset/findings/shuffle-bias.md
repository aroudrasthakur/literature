# Finding: the existing simulators deal a biased set of games

**Date:** 2026-12-26  
**Status:** Open. The existing code is unchanged; fixing it needs separate approval.  
**Severity:** Affects test coverage. It does not affect the game engine or the new generator.

## What is affected

`tapeFromSeed` in `packages/game-engine/sim/prng.ts` and `evals/game-engine/helpers/tape.ts` is the same 32-bit linear congruential generator. It supplies the deals for:

- `packages/game-engine/sim/runner.ts`, and so the stress run
- `packages/game-engine/bench/run.ts`
- `evals/game-engine/generators/simulations.ts`
- `evals/game-engine/generators/record-replay.ts`

`packages/simulator` does not use it.

## Measurement

20,000 deals each through the real `initializeGame`, on Node 22.14.0 and again on Node 24.11.1 with the same figures:

| Source                                  | Mean chi-squared per card (about 5 expected) | Cards over the limit (of 54) | Distinct low-bit draw tuples (about 14,970 expected) |
| --------------------------------------- | -------------------------------------------- | ---------------------------- | ---------------------------------------------------- |
| Simulator tape                          | 732.99                                       | 42                           | 32                                                   |
| Eval tape                               | 732.99                                       | 42                           | 32                                                   |
| Same generator, well-mixed seeds        | 739.04                                       | 44                           | 32                                                   |
| Generator streams (`literature-rng/v1`) | 4.90 and 5.02                                | 0                            | 14,938 and 15,010                                    |

The script is in the appendix of [DATASET_EVALS.md](../../../docs/DATASET_EVALS.md).

## Cause

The engine turns a word into a bounded number with a remainder. For bounds of 2, 4, 8, 16 and 32 that keeps only the word's lowest bits. In a generator with modulus 2^32 and an odd increment, the lowest five bits of every output depend only on the lowest five bits of the seed. Those five shuffle draws therefore take 32 joint values instead of 32,768.

The engine's rejection sampling is correct: uniform words give uniform deals.

## What it means

- Simulator, stress and eval results are still valid for the games they played.
- Those games cover a much narrower range of deals than their count suggests.
- Using more seeds, or hashing the seeds, does not help.

## Possible fix

Replace both functions with a hash-based stream, such as the SHA-256 counter construction in `packages/simulator/src/rng/streams.ts`. Every seeded game would then change, so anything that relies on a particular seed, such as a saved failure or a benchmark baseline, would need to be checked and regenerated.
