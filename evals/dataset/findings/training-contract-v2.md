# Training contract note for `literature-dataset/2`

**Date:** 2026-12-27  
**Status:** Required before production generation. `ml/` and `docs/DATASET_CONTRACT.md` are unchanged.

## What `/2` adds

- Schema version `literature-dataset/2` on all seven tables.
- Decision-time retention in `retainedEvents` and `retainedSeatEvents`.
- Replay snapshots on each accepted action and each WAIT.
- Roster rating, `memoryConfigId`, and capacity.
- Versions `memoryVersion` (`symbolic-v1`) and `beliefProvider` (`symbolic/1`).
- Actor-view ages: `eventsAgo`, `missingLater`, and `requestsAgo` only when every later event is retained.
- Declaration pacing marked known or unknown.

## What current training examples cannot carry

Training examples today use schema version 1, a different history shape, and reject `own_ballot` and `own_declaration`.

An adapter must preserve authorized fields, report anything it cannot carry, and must not invent missing private events or decision times.

These `/2` facts have no current training field:

- Deal-group splits
- Censored truncated outcomes
- Partial retention and decision-time snapshots
- Memory and provider versions
- `requestsAgo` omission when a later event is missing
- Unknown declaration pacing

## Production block

Production generation stays blocked until the dataset owner and the training owner agree the contract. Phase 4 does not generate that dataset.
