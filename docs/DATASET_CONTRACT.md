# Literature AI dataset contract

This note records the training-side dataset interface. Production dataset generation is owned separately and is still pending. Training must consume schema version 1 until a coordinated schema change is agreed.

## Schema

Supervised and imitation JSONL examples use `schemaVersion: 1` and ruleset `literature-6p-v1.1` version `1.2`.

### Supervised example

| Field              | Meaning                                                      |
| ------------------ | ------------------------------------------------------------ |
| `gameId`           | Complete-game identifier used for split isolation            |
| `observationIndex` | Seat observation order                                       |
| `observation`      | Authorized player observation; privileged keys are rejected  |
| `history`          | Retained public events in observation order                  |
| `difficulty`       | Integer rating from 0 to 100                                 |
| `constraints`      | `[54, 6]` ownership constraint matrix                        |
| `trueOwners`       | Privileged ownership labels used only as supervision targets |
| `unresolvedMask`   | Cards still in play                                          |
| `unknownOwnerMask` | Cards whose owner is not already known to the observing seat |

### Imitation example

Imitation examples add `candidates` in exact legal order and `selectedIndex`. Demonstrations are training inputs. Cached logits are not a valid demonstration format.

## Splits

Training and validation must be partitioned by complete `gameId`. A game cannot appear in more than one split. External validation files and split manifests are supported. Overlap is rejected.

## Coordination

If production generation needs a schema change, document the requirement and wait for agreement. Do not introduce a second competing schema. Adapters are allowed only when they preserve the version 1 fields above.

Production dataset validation remains pending until that dataset is available.
