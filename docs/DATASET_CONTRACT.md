# Literature AI dataset contract

This note records the training-side dataset interface. Production dataset generation is owned separately and still needs owner approval. The owner approved the `/2` training intake on 2026-12-28.

## Schema

The seven `literature-dataset/2` tables remain canonical. Training consumes `literature-training-view/3` records reconstructed by the TypeScript adapter. Python schema version 1 and `literature-training-view/2` are not accepted. Silent conversion from `/2` to version 1 is refused.

Python does not rebuild actor inputs, public projection or memory. It loads the exported training view and keeps targets in a separate object.

### Training view

| Field           | Meaning                                                         |
| --------------- | --------------------------------------------------------------- |
| `schemaVersion` | `literature-training-view/3`                                    |
| `datasetSchema` | `literature-dataset/2`                                          |
| `gameId`        | Complete-game identifier                                        |
| `dealGroupId`   | Split group; required                                           |
| `split`         | `train`, `validation` or `test`; `tactical_holdout` is rejected |
| `decisionId`    | Opaque join key                                                 |
| `input`         | Ego-relative actor input                                        |
| `targets`       | Separate supervision object                                     |
| `metadata`      | Policy, decision source, disposition and objective eligibility  |

Metadata stays outside the actor input and is not a model feature. Imitation eligibility is decided per record. Approved imitation policies are `heuristic-balanced/1`, `heuristic-cautious/1` and `heuristic-bold/1`. Basic remains conditional and is not imitation-eligible. Random actions, random fallbacks, privileged actions and forced single-legal-action decisions are never default imitation demonstrations. Python recomputes eligibility and rejects conflicting metadata. A censored outcome is never value-eligible.

### Actor input

Training consumes the allowlisted actor input: `difficulty`, `remainingMs`, `ownHand`, `legalActions`, `table`, `history`, `privateHistory` and `pacing`. Seats are relative: 0 is the acting seat. Absolute seat identifiers and privileged keys are rejected.

Private history may contain `initial_hand`, `own_ballot` and `own_declaration`. Public history uses the simulator event kinds. Partial-memory fields `missingLater` and omitted `requestsAgo` are preserved.

### Targets

| Field               | Meaning                                        |
| ------------------- | ---------------------------------------------- |
| `action`            | Ego-relative action, or null for a wait        |
| `actionProbability` | Recorded behaviour probability, or null        |
| `owners`            | Relative owner per card, or null once resolved |
| `unknownMask`       | Unresolved cards outside the actor's own hand  |
| `outcome`           | `win`, `loss` or `censored`                    |

A truncated game is included for ownership labels. Its outcome is `censored`, not a loss, a draw or zero. Value targets use finished games only.

## Splits

Training and validation must be partitioned by `dealGroupId`. A deal group cannot appear in more than one split. The same `gameId` also cannot cross splits. Missing `dealGroupId` is rejected. External validation files and split manifests are supported. Overlap is rejected. TypeScript verification also rejects rotational and team-swapped copies that cross splits, including across blocks and corpus directories. Python rejects deal-group, game and decision conflicts in exported views.

## Coordination

Do not introduce a second competing dataset. The training view is an adapter over the seven `/2` tables, not a replacement for them.

Production dataset validation remains pending until the owner authorizes generation of that dataset.
