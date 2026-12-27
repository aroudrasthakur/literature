# Finding: issues in the training environment that affect its data

**Date:** 2026-12-26  
**Status:** Open. `ml/` is maintained separately and is unchanged. Fixes are for its owner to decide.  
**Severity:** Affects games collected through `ml/bridge`. It does not affect the game engine or `packages/simulator`.

Measured on commit `50a639f` with a scratch copy of `ml/`. Seats chose uniformly among legal actions.

## Summary

| Issue                                      | Measured                                                                                   | Effect                                         |
| ------------------------------------------ | ------------------------------------------------------------------------------------------ | ---------------------------------------------- |
| Biased shuffle                             | 6,000 deals: mean chi-squared 226.0 per card (about 5 expected), 38 of 54 cards over 24.36 | Training sees a skewed set of deals            |
| Seed visible to seats                      | The default game ID is `train-<seed>` and is part of every observation                     | A reader of the ID can recompute the deal      |
| Stalled and failed games                   | Of 60 games: 30 finished, 15 raised an error, 15 hit a 5,000-transition cap                | Half of random-play games never reach a result |
| Clock does not move                        | Logical time stayed 0 except when a timer fired                                            | Remaining time is always the full phase        |
| Repeated identical request is not recorded | 11 of 13,063 requests, in 11 of 60 games, even at difficulty 100                           | Full memory is not complete                    |

## Details

**Biased shuffle.** `tapeFromSeed` in `ml/bridge/engine_server.ts` is the generator described in [shuffle-bias.md](shuffle-bias.md). The cause and the possible fix are the same.

**Visible seed.** `LiteratureAECEnv.reset` never passes a game ID, so the default is always used. The current model features do not read the ID as a number, so no present model is known to use it. The information is still inside the observation.

**Stalled and failed games.**

- `eligibleSeats` counts a seat whenever its legal-actions kind is not `none`. A seat that has already voted, or cannot add anything, still counts.
- The environment then always picks the first such seat, and `step(None)` makes no progress while any seat counts. 13 games stalled this way in `endgame_vote` and 2 in `endgame_idle`.
- The 15 errors were `assignment ownerOptions cannot be empty`. This is a legal position: a missing card has no possible teammate when both teammates have no cards, and the phase ends at its deadline.

**Repeated requests.** `SeatMemory` recognises a new request by a change in `latestRequest`. The same request made twice in a row leaves that field unchanged. All 11 missing requests were of this kind. In the engine's public view, a `turn_started` or `endgame_started` event at a revision above 0 marks a resolved request, repeated or not.

## Compatibility with `literature-dataset/1`

The two formats are separate and are not merged. An export adapter would have to deal with the following:

| Topic           | `literature-dataset/1`                  | Current training examples                                            |
| --------------- | --------------------------------------- | -------------------------------------------------------------------- |
| Schema version  | `literature-dataset/1`                  | `1`                                                                  |
| Player IDs      | A1, B1, A2, B2, A3, B3                  | The same                                                             |
| Decision time   | `remainingMs`                           | No time field. Remaining time read 59.8 s where the truth was 32.9 s |
| Private events  | `own_ballot`, `own_declaration`         | Event types reject both                                              |
| Split unit      | Deal group                              | Game, unless an external split manifest is given                     |
| Truncated games | Marked; outcome is censored             | No outcome or truncation field                                       |
| Forgetting      | One TypeScript implementation (Phase 4) | A Python implementation with other formulas                          |

An adapter must report anything it cannot carry over. Dropping the private events or the decision time silently is not acceptable, and neither is adding an identifier or a restricted field to fill a gap.
