# Pre-Phase 6 dataset contract compatibility

**Date:** 2026-12-28  
**Status:** Owner approved on 2026-12-28. Training consumes `literature-training-view/2`. Python schema version 1 is retired.

The simulator writes `literature-dataset/2`. After the 2026-12-28 approval, Python training consumes `literature-training-view/2`. Schema version 1 JSONL is rejected.

## Compatibility matrix

| Topic                     | Simulator `/2`                          | Training schema 1                                 | Status              | Required change                                           | Data-loss risk                             | Leakage risk                                             |
| ------------------------- | --------------------------------------- | ------------------------------------------------- | ------------------- | --------------------------------------------------------- | ------------------------------------------ | -------------------------------------------------------- |
| Schema version            | `literature-dataset/2`                  | integer `1`                                       | Incompatible        | Owner-approved contract                                   | High if silently rewritten                 | Low                                                      |
| Tables                    | Seven normalized tables                 | One JSONL example per decision                    | Adapter needed      | Keep `/2`; do not add a second dataset                    | High if histories are flattened carelessly | Medium if restricted tables are joined into actor inputs |
| Card and seat IDs         | Engine catalog, A1–B3                   | Same catalog                                      | Compatible          | None                                                      | None                                       | None                                                     |
| Observation               | Ego-relative actor input                | Engine `PlayerObservation`                        | Incompatible shapes | Training must consume actor inputs or an approved mapping | High                                       | High if `gameId` or hidden fields are copied             |
| Decision IDs              | Opaque `decisionId`                     | `observationIndex`                                | Incompatible        | Adapter or contract change                                | Medium                                     | Low                                                      |
| Public events             | `kind`-tagged rows                      | `eventType` history                               | Incompatible        | Mapping must be explicit                                  | High                                       | Medium                                                   |
| Private events            | `own_ballot`, `own_declaration`         | Rejected event types                              | Incompatible        | Training schema change                                    | High if dropped                            | High if another seat's events are added                  |
| Memory                    | `retainedEvents` / `retainedSeatEvents` | Full supplied history                             | Incompatible        | Preserve snapshots                                        | High if forgotten events return            | High                                                     |
| Partial memory            | `missingLater`, omitted `requestsAgo`   | No equivalent                                     | Incompatible        | Training schema change                                    | High                                       | High                                                     |
| Timing                    | `remainingMs`, `msAgo`                  | Optional `nowMs` only                             | Incomplete          | Carry remaining time                                      | Medium                                     | Low                                                      |
| Legal actions             | Ego-relative mask                       | Candidate list                                    | Mappable with care  | Explicit conversion                                       | Medium                                     | Low                                                      |
| Ownership targets         | `owners`, `unknownMask`                 | `trueOwners`, `unknownOwnerMask`                  | Different masks     | Do not rename silently                                    | Medium                                     | High if targets enter actor inputs                       |
| Outcomes                  | `win` / `loss` / `censored`             | No truncation field                               | Incompatible        | Carry censored outcomes                                   | High if truncated games become losses      | Low                                                      |
| Provenance and difficulty | Roster, rating, `memoryConfigId`        | Integer difficulty                                | Partial             | Carry versions                                            | Medium                                     | Medium if policy IDs leak                                |
| Deal groups               | `dealGroupId` splits                    | Optional `dealGroupId`; default split is `gameId` | Partial             | Deal-group isolation                                      | Medium                                     | Split leakage                                            |
| Holdout                   | `tactical_holdout`                      | No holdout split                                  | Incompatible        | Exclude from training loaders                             | Low                                        | High if included                                         |
| Tactical sidecar          | `literature-tactical/1`                 | None                                              | Separate            | Keep out of actor inputs and approved targets             | Low                                        | High if estimates become features                        |

## Decision

Keep `literature-dataset/2` as the canonical simulator contract. Use `literature-training-view/2` as a validated adapter. Do not emit schema version 1 records from `/2` tables.

The owner approved the `/2` intake, ego-relative actor inputs, `dealGroupId` isolation and censored outcomes. The experimental initial-hand prior stays in place.
