# Literature AI dataset contract

This note records the training-side dataset interface. Production dataset generation is owned separately. The owner approved the `/2` training intake on 2026-12-28. A sealed training bundle may be validated without the original canonical corpora.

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

Metadata stays outside the actor input and is not a model feature. Imitation eligibility is contract `literature-imitation-eligibility/1`. Approved imitation policies are the current identifiers `heuristic-balanced/1/4c55be1d`, `heuristic-cautious/1/3538c124` and `heuristic-bold/1/339f62ef`. A matching name with a different settings hash is not approved. Basic remains conditional and is not imitation-eligible. Random actions, random fallbacks, privileged actions and forced single-legal-action decisions are never default imitation demonstrations. Python recomputes eligibility and rejects conflicting metadata. An older `/3` export that marked forced actions as imitation-eligible must be re-exported from `literature-dataset/2`. A censored outcome is never value-eligible.

The generator does not record a separate per-decision fallback flag. Heuristic policies do not fall back to random play. Eligibility therefore uses the recorded policy ID, disposition, legal-action count and provenance. A `decisionSource` of `random` is never imitation-eligible.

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

Training and validation must be partitioned by `dealGroupId`. A deal group cannot appear in more than one split. The same `gameId` also cannot cross splits. Missing `dealGroupId` is rejected. External validation files and split manifests are supported. Overlap is rejected. TypeScript verification also rejects rotational and team-swapped copies that cross splits, including across blocks and corpus directories. Python validates nested view manifests as one dataset: duplicate decisions, duplicate games across blocks, split conflicts, missing files, cyclic references, nested checksum identity and incorrect record counts are rejected. Manifest-backed production shards must declare a row count and a 64-character SHA-256 of the decompressed JSONL bytes. A declared empty split block is valid when its manifest, schema and zero count agree. Standalone JSONL remains available for development and is not treated as a manifest-verified production shard. Training entry points still reject a required empty split. Imitation training consumes only the stored `train` split. Validation records are used only for validation. Test records are not used for training, tuning or checkpoint selection.

## Coordination

Do not introduce a second competing dataset. The training view is an adapter over the seven `/2` tables, not a replacement for them.

Validate a transferred training bundle with `python -m literature_ai.data.validate_views <view-directory>` after the move. The validator resolves portable relative paths from the manifest that names them and rejects absolute machine-specific paths. When `restricted-provenance.json` is present, validation checks the provenance contract, represented-game identities and the integrity binding. Restricted provenance stays outside actor inputs.
