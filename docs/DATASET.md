# Literature — Dataset Specification

**Version:** 0.11 (Phase 6 distributed generation release gate)  
**Date:** 2026-12-28  
**Status:** `literature-dataset/2` remains the canonical simulator dataset. Training consumes `literature-training-view/3`. Python schema version 1 and view `/2` are retired. Independent corpora can be verified, merged by portable manifest, and exported as a self-contained training bundle. Production generation still needs owner approval before the one-million-record corpus is written.  
**Related:** [DATA_GENERATOR.md](DATA_GENERATOR.md), [DATASET_EVALS.md](DATASET_EVALS.md), [TRAINING_sam.md](TRAINING_sam.md), [AI.md](AI.md) (unapproved draft)

## 1. How to read this document

Each decision carries one of these labels:

| Label        | Meaning                                                         |
| ------------ | --------------------------------------------------------------- |
| **Approved** | Decided by the project owner on 2026-12-26                      |
| **Default**  | Experimental starting value. Change it through measurement      |
| **Proposed** | Needs owner approval before the phase that depends on it starts |
| **Deferred** | Out of scope for the initial version                            |

[RULES.md](RULES.md) and [GAME_ENGINE.md](GAME_ENGINE.md) are authoritative for gameplay. This document does not redefine rules or model architecture. Report conflicts before implementing.

## 2. Objective

Produce a reproducible synthetic gameplay dataset for:

- Hidden card ownership inference.
- Imitation of separately evaluated, competent policies.
- Memory and difficulty experiments.
- Tactical curricula and held-out tactical evaluation.
- Value estimation from recorded outcomes.

The dataset does not replace on-policy rollouts. Reinforcement learning collects its own trajectories; see [TRAINING_sam.md](TRAINING_sam.md).

Human gameplay is **Deferred** until consent, retention and deletion policies exist.

## 3. Structure

**Approved.** The replay is the source of truth. Every other table can be rebuilt from it with the recorded engine and generator versions.

```mermaid
flowchart LR
    R["replays (restricted)"] --> P["public_events"]
    R --> S["seat_events"]
    R --> A["actor_inputs"]
    R --> B["behavior (restricted)"]
    R --> L["labels (restricted)"]
    R --> G["games (restricted)"]
    P --> LD["Actor loader: explicit allowlist"]
    S --> LD
    A --> LD
    B -. target only .-> T["Training targets"]
    L -. target only .-> T
    G -. selection and rewards only .-> T
```

| Table           | One row per                               | Actor features may come from it                      |
| --------------- | ----------------------------------------- | ---------------------------------------------------- |
| `public_events` | Accepted transition                       | Yes, up to the decision's cursor                     |
| `seat_events`   | Private event legitimately seen by a seat | Yes, own seat only, up to the decision's cursor      |
| `actor_inputs`  | Policy decision                           | Yes, through the allowlist in section 5              |
| `behavior`      | Seat opportunity to act                   | No. The chosen action is a target                    |
| `labels`        | Policy decision                           | No. Targets only                                     |
| `games`         | Game                                      | No. Selection, splitting and reward calculation only |
| `replays`       | Game                                      | No. Replay, debugging and derivation only            |

```text
<release>/
  manifest.json
  actor/
    public_events/part-*.jsonl.gz
    seat_events/part-*.jsonl.gz
    actor_inputs/part-*.jsonl.gz
  restricted/
    replays/  behavior/  labels/  games/      part-*.jsonl.gz
```

Shards are assigned by a hash of the game ID. File names, shard numbers and row order must not reveal scenario, policy, split, outcome or truncation.

## 4. Table definitions

Every row has `schemaVersion`, which is `literature-dataset/2`, and `gameId`. **Approved.** Seats are named A1, B1, A2, B2, A3 and B3, in table order; the letter is the team. **Approved.** Card IDs, set IDs and seat order follow the engine's canonical catalog. Times are integer milliseconds on the logical clock.

### 4.1 `public_events`

Built only from `getPublicState`, never from engine domain events.

| Field              | Content                                                                                                                    |
| ------------------ | -------------------------------------------------------------------------------------------------------------------------- |
| `eventIndex`       | Position in the game's public sequence, starting at 0 for the initial view                                                 |
| `atMs`             | Logical time of the event                                                                                                  |
| `event`            | Typed event derived by comparing consecutive public views, such as request resolved, set locked, volunteer or tally change |
| `cardCountChanges` | Change in each seat's card count caused by this event                                                                      |
| `view`             | Allowlisted view: phase, phase time remaining, card counts, scores, awarded sets, latest request, volunteers and tally     |

Rules confirmed against the current engine:

- **Final hands are removed.** `getPublicState` includes `finalHands` once a game finishes. They are stored only in `games`.
- **Voter identity is absent.** The engine's `VOTE_CAST` event names the voter; the public view does not.
- **A ballot that closes a round without a majority is not visible in any tally.** It must not appear here. The voter keeps it through `seat_events`.
- **Card counts are recorded at every event.** When a set is settled, the count drops legitimately show how many of its cards each player held.
- A repeated identical request is a new event even though `latestRequest` looks unchanged. In the current engine, a `turn_started` or `endgame_started` public event at a revision above 0 marks a resolved request.

### 4.2 `seat_events`

Information one seat legitimately knows that other seats do not.

| Kind              | Content                                           |
| ----------------- | ------------------------------------------------- |
| `initial_hand`    | The seat's nine starting cards                    |
| `own_ballot`      | The candidate this seat voted for, and the round  |
| `own_declaration` | The six owners this seat asserted, once submitted |

Each row has `seatId`, `seatEventIndex` and `afterEventIndex`, which fixes its position in the public sequence. Later hand changes are not repeated, because every card movement is already public. Validation confirms that the initial hand plus public events reproduces each recorded hand.

### 4.3 `actor_inputs`

The information available immediately before the action.

| Field                | Content                                                             |
| -------------------- | ------------------------------------------------------------------- |
| `decisionId`         | Opaque join key                                                     |
| `seatId`             | Acting seat                                                         |
| `eventCursor`        | Last public event the seat has seen                                 |
| `seatEventCursor`    | Last private event the seat has seen                                |
| `ownHand`            | Current hand                                                        |
| `legalActions`       | `LegalActionsView`, unchanged, including its order                  |
| `remainingMs`        | Time left in the phase when the policy was invoked                  |
| `difficulty`         | This seat's own configured rating                                   |
| `memoryConfigId`     | Versioned memory configuration                                      |
| `retainedEvents`     | `"all"`, or the exact retained event indices used for this decision |
| `retainedSeatEvents` | The same, for the seat's own private events                         |

History is stored by reference. Embedding it in every decision cost 4.9 MB per game in a probe, against 0.55 MB without it.

The current public view stays available whatever is retained. A remembered event gives its content and its card count changes, not its old view, because an old view repeats the request before it.

The actor loader also returns `missingLater`, and `requestsAgo` when no later public event is missing. Context comes from the remembered event's own row. A missing context field drops the inference. The loader does not search earlier rows for a forgotten phase.

Rating 100 keeps every authorized event and stores `'all'`. Lower ratings store the exact retained indices used for that decision. `full-history/1` remains a Phase 3 identifier only.

### 4.4 `behavior`

One row for every turn. A seat has a turn at each public event that leaves it in the acting group. Fields that do not apply are null: a `WAIT` has no action, and a turn in which no policy was asked has no `decisionId` or probability.

| Field               | Content                                                                       |
| ------------------- | ----------------------------------------------------------------------------- |
| `seatId`            | Acting seat                                                                   |
| `decisionId`        | Present for `ACT` and `WAIT`, otherwise null                                  |
| `disposition`       | See section 6                                                                 |
| `action`            | The submitted `PlayerAction`, or null                                         |
| `policyId`          | Policy name, version and configuration hash                                   |
| `informationRegime` | `authorized`, or `privileged` when the policy or its script used hidden state |
| `actionProbability` | Probability of the action, or of waiting, or null if not defined              |
| `resultEventIndex`  | Public event produced, or null                                                |

The configured waiting rate is part of the behaviour. With a rate `w`, an action that the policy chose with probability `p` is stored as `(1 - w) * p`, and a configured wait as `w`. A policy that itself decides to wait does so for certain, stored as 1.

### 4.5 `labels`

| Field         | Content                                                                              |
| ------------- | ------------------------------------------------------------------------------------ |
| `decisionId`  | Join key                                                                             |
| `owners`      | 54 entries: true owner before the action as a seat index, or null for resolved cards |
| `unknownMask` | 54 flags: true where the card is unresolved and not in the actor's own hand          |

Neural belief predictions are not stored as dataset inputs. **Approved.** If kept for debugging, they go in a separate, versioned table that no loader reads by default.

### 4.6 `games`

| Field         | Content                                                                                |
| ------------- | -------------------------------------------------------------------------------------- |
| `dealGroupId` | Split group; see section 9                                                             |
| `split`       | `train`, `validation`, `test` or `tactical_holdout`                                    |
| `provenance`  | `natural`, `authored_deal`, `branch` or `scripted`; see section 7                      |
| `tags`        | Scenario and coverage tags                                                             |
| `roster`      | Policy and difficulty for each seat                                                    |
| `scoreEvents` | Raw events: `eventIndex`, `setId`, winning team, declaring seat and outcome            |
| `termination` | `finished` or `truncated`                                                              |
| `truncation`  | Null, or the reason and transition count                                               |
| `winner`      | Winning team, or null when truncated                                                   |
| `scoresAtEnd` | Score when the game stopped. It is a final score only when `termination` is `finished` |
| `finalHands`  | Revealed hands for finished games, or null                                             |

Rewards are not stored. Training computes them from `scoreEvents` and `termination`. **Approved.**

### 4.7 `replays`

| Field       | Content                                                                                                    |
| ----------- | ---------------------------------------------------------------------------------------------------------- |
| `versions`  | Engine commit and source hash, ruleset fields, generator, stream and Node versions                         |
| `seeds`     | Corpus, deal index, game index and stream version. Never the master seed                                   |
| `init`      | Seats, start time and the random words consumed                                                            |
| `steps`     | Full command, logical time, random words consumed, trigger (`player` or `deadline`) and action probability |
| `turns`     | In each step: what became of the turns of the other seats in the acting group. Waits have a time           |
| expiry      | In each deadline step: `expiryCause` and `automaticResult`; see section 6                                  |
| origin      | `dealGroupId`, `provenance`, `tags` and `roster`, as in `games`, so that every table can be rebuilt        |
| `finalHash` | SHA-256 of the canonical final engine state                                                                |
| status      | `termination` and `truncation`, as in `games`                                                              |
| `parent`    | For branches: parent game and the step at which it diverges                                                |

Record both ruleset fields: the current engine reports ID `literature-6p-v1.1` with version `1.2`.

## 5. Information boundary

**Approved.** Separating tables is not sufficient. The actor loader builds a new object from named fields and fails on anything it does not recognise.

| Allowed actor features                                                   | Source                              |
| ------------------------------------------------------------------------ | ----------------------------------- |
| Own hand, legal actions, remaining time, own difficulty                  | `actor_inputs`                      |
| Current public view                                                      | `public_events` at `eventCursor`    |
| Retained public events                                                   | `public_events` in `retainedEvents` |
| Own private events up to the cursor, subject to the memory configuration | `seat_events`, same seat only       |

The loader must:

- Read each field by name. Never pass through a whole row or spread an object.
- Reject unknown fields and unknown schema versions.
- Reject any event after the decision's cursor.
- Convert seats to an ego-relative order and drop raw seat, game and decision IDs.
- Return targets in a separate object that the actor's forward pass cannot reach.

The reference implementation is `packages/simulator/src/loader`. Its actor part opens only files under `actor/`. Game and decision IDs are returned beside an input as join keys, never inside it.

Never expose these to the actor:

- Other hands, owner labels, final hands or the deal.
- Any future event, score or outcome, or whether the game was truncated.
- Seeds, random words, or IDs that could reveal them.
- Provenance, tags, split, policy identity or information regime for any seat, including its own.
- Another seat's difficulty, memory, ballot, assignments or `behavior` rows.
- Forgotten events, including through counts, caches or summaries.

Some leaks do not come from fields. DATA_GENERATOR.md covers timing. Section 7 covers selection and scripted play.

### 5.1 Identifiers

**Approved.** `gameId` is part of the engine's observation, so it must not contain a seed. Existing simulators use IDs such as `sim-42`, which must not be copied. IDs are derived one-way from a 256-bit master seed; see [DATA_GENERATOR.md](DATA_GENERATOR.md) section 4. The master seed appears only in the restricted manifest.

## 6. Dispositions: acting, waiting and running out of time

**Approved in principle.** `WAIT` is a dataset record, not an engine action, and never becomes an engine command.

| Disposition       | Meaning                                                              | Policy invoked | In `actor_inputs` |
| ----------------- | -------------------------------------------------------------------- | -------------- | ----------------- |
| `ACT`             | The policy submitted a legal action and the engine accepted it       | Yes            | Yes               |
| `WAIT`            | The policy had at least one legal action and chose not to submit     | Yes            | Yes               |
| `NO_LEGAL_ACTION` | The seat belongs to the acting group but has nothing legal to submit | No             | No                |
| `SUPERSEDED`      | Another seat acted before this seat was ready                        | No             | No                |
| `OVERRUN`         | The seat's thinking time passed the deadline                         | No             | No                |

`NO_LEGAL_ACTION` covers, for example, an assignment with a missing card when both teammates are empty-handed, or an endgame initiation by a player with no cards.

Deadline expiry is an engine transition in `replays`, not a player decision. Its record gives:

- `expiryCause`: `wait`, `overrun`, `no_legal_action` or `mixed`. `mixed` means that some seats waited and others overran. A seat with nothing to submit, such as one that has voted, counts as a cause only when no seat could have acted.
- `automaticResult`: what the engine then did: `turn_vote`, `selection_cancelled`, `assignment_timeout`, `random_teammate`, `vote_round`, `random_vote_winner` or `endgame_set_locked`. A cancelled selection that used up the question time is a `turn_vote`.

A turn that overran is stored as `SUPERSEDED` when another seat acted in time, because the overrun never took effect. A seat with no legal action is always `NO_LEGAL_ACTION`. After any accepted action, each seat that may still act has a new turn. The replay check compares all of this with the engine.

`WAIT` rows are excluded from initial imitation and kept for later policy training and evaluation. The training loader returns them only when asked. Forced decisions with one legal action stay in the export for ownership and value use, and are excluded from default imitation.

## 7. Provenance and selection

**Approved.** Provenance describes how a game was produced. Difficulty, roster and tactical tags are separate attributes, not extra categories.

| Provenance      | Description                                                     | Initial ownership training | Imitation                       |
| --------------- | --------------------------------------------------------------- | -------------------------- | ------------------------------- |
| `natural`       | Uniform deal, authorized policies, no selection on hidden state | Yes                        | Approved policies only          |
| `authored_deal` | Chosen deal, authorized policies                                | No, pending evaluation     | Curriculum experiments only     |
| `branch`        | A recorded game continued from a different action               | No, pending evaluation     | Curriculum experiments only     |
| `scripted`      | One or more seats followed a script                             | No, pending evaluation     | Never, for privileged decisions |

- Natural games include random, heuristic and mixed-strength rosters.
- Targeted data is not permanently excluded from ownership training. Admitting it requires a calibration comparison on natural held-out games; see [DATASET_EVALS.md](DATASET_EVALS.md).
- A natural game may carry tactical tags found by mining. The game stays in the natural distribution, but a subset chosen by a tag that reads hidden state does not.
- Choosing positions by their hidden cards changes the ownership odds the model learns. A privileged script also makes public actions carry information that no honest player had.

## 8. Tactical coverage

Each tactical concept needs positive, negative and ambiguous examples:

- Opponent collection and progressive threat, at different confidence levels.
- Teammate opportunity and turn handover.
- Incorrect declarations that help, hurt or are unclear.
- Sets controlled by opponents, whether proven or only suspected.
- Stale, disconnected and forgotten evidence.
- Endgame, voting and timeout transitions.

A tag states only what was established. `possible_sacrifice` is a structural pattern. `supported_sacrifice` requires the information-set evidence defined in [DATA_GENERATOR.md](DATA_GENERATOR.md) section 9. No record is labelled optimal.

Tactical estimates are stored in a restricted `literature-tactical/1` sidecar, not in actor inputs and not as extra `literature-dataset/2` fields. Each row records the decision, concept, baseline and candidate, evaluation scope, conditioning regime, world count and weights, continuation policy, replicate counts, outcome estimate, uncertainty bounds, truncation, classification, estimator version, and lineage. Unsupported, inconclusive, ambiguous, experimental, authored-fixture and `actual_state` rows are not policy targets. Reported intervals are intersected with the outcome support `[-1, 1]` after the statistical interval is computed. Under this ruleset an incorrect declaration does not hand the turn to a teammate: the declarer keeps the turn if cards remain.

## 9. Splits

- Split by `dealGroupId`, never by game or decision. **Approved.**
- Seat rotations, branches, memory variants, relabelled copies and replays of a deal share its group.
- Verification also treats a team-swapped deal as related. A related deal in two splits is rejected. Stored splits are not rewritten.
- The same isolation check applies across blocks, shards and corpus directories. Conflicting stored splits are rejected rather than reshuffled.
- Independently generated production corpora are combined with `corpus-merge` or `merge-views`. Merge verifies each source, keeps the original split assignments, and rejects duplicate games, duplicate decisions, identical deals, rotated deals and team-swapped deals. Related scenario games that share a `dealGroupId` stay together. Original corpora are not modified.
- Ratio: 80% train, 10% validation, 10% test. **Default.**
- A game's split is a hash of its group ID and a fixed salt, so adding games never moves existing ones.
- The tactical holdout uses its own seed namespace and authored deals. It is never used for training, tuning or threshold selection. Deal fingerprints, normalised for seat rotation, are checked against every other split.
- The split of each game is stored in `games` only, and the salt only in the restricted manifest.
- Held-out policies used for evaluation are listed in the manifest.

## 10. Truncated games

**Approved.**

- `termination` is `truncated`, with a reason. `winner` and `finalHands` are null.
- Ownership labels stay valid for every recorded decision.
- Score events before truncation are real and are kept.
- Outcome targets are censored, not zero and not a loss.
- The 1% limit is provisional and is assessed per policy type and per scenario category, not only overall.

## 11. Storage and release

**Approved:** gzip-compressed JSONL with canonical key order and no wall-clock timestamps or machine details in data files. Parquet is **Deferred** until pilot measurements justify it.

Probe sizes for one cautious heuristic policy, averaging 268 transitions per game. The probe format differs from this schema, so treat these as planning figures:

| Stored form                   | Raw per game | Gzipped per game |
| ----------------------------- | ------------ | ---------------- |
| Commands and engine events    | 97 KB        | 4 KB             |
| Public view per transition    | 224 KB       | 6.3 KB           |
| Full observation per decision | 553 KB       | 14.5 KB          |
| Observation plus history      | 4,867 KB     | 155 KB           |

Measured in Phase 2 on 200 natural games of random play, averaging 233 transitions:

| Table           | Rows per game | Raw per game | Gzipped per game |
| --------------- | ------------: | -----------: | ---------------: |
| `replays`       |             1 |        61 KB |           5.5 KB |
| `public_events` |           234 |       146 KB |           9.0 KB |
| `seat_events`   |            14 |       4.4 KB |           0.3 KB |
| `actor_inputs`  |           232 |       458 KB |          16.4 KB |
| `behavior`      |           232 |        83 KB |           7.6 KB |
| `labels`        |           232 |       137 KB |           7.2 KB |
| `games`         |             1 |       1.8 KB |           0.1 KB |
| **Total**       |               |   **892 KB** |        **46 KB** |

Measured in Phase 3 on 400 games of the default heuristic mix, averaging 158 transitions. `behavior` now has a row for every turn:

| Table           | Rows per game | Raw per game | Gzipped per game |
| --------------- | ------------: | -----------: | ---------------: |
| `replays`       |             1 |        51 KB |           4.5 KB |
| `public_events` |           159 |       101 KB |           6.5 KB |
| `seat_events`   |            20 |       5.8 KB |           0.4 KB |
| `actor_inputs`  |           157 |       292 KB |            11 KB |
| `behavior`      |           174 |        62 KB |           5.5 KB |
| `labels`        |           157 |        94 KB |           5.0 KB |
| `games`         |             1 |       1.9 KB |           0.1 KB |
| **Total**       |               |   **608 KB** |        **33 KB** |

At these rates 100,000 games need about 4.6 GB of random play or 3.3 GB of the heuristic mix. The legal action lists make up most of `actor_inputs`.

Each release has a public manifest (schema version, engine commit, ruleset fields, generator version, configuration hash, statistics, checksums, validation report) and a restricted manifest (master seed, stream versions, policy list and split salt).

Generated data is never committed to Git. `/datasets/` and `/literature-production/` are ignored. Prefer an output directory outside the repository and outside OneDrive.

### Portable production layout

```text
literature-production/
  pc1/                 canonical restricted corpus
  pc2/                 canonical restricted corpus
  merged/              merge manifest with relative source paths
  merged-views/        self-contained literature-training-view/3 bundle
  merged-views-train/  optional split export
```

Merge manifests store POSIX-style paths relative to the manifest that names them. Sibling references such as `../pc1` are allowed inside one bundle. Absolute paths, drive letters, UNC paths and traversal outside the bundle are rejected. Symbolic links are followed only when the resolved target stays inside the bundle. Destination and temporary paths are compared after normalization, Windows casing and real-path resolution. A merge, view merge or export refuses a destination or temporary directory that overlaps a source. Destination occupancy is checked before any destructive write. Failure cleanup removes only the temporary directory created by that invocation and never deletes a previously published `manifest.json` or any source corpus. Moving the complete `literature-production` directory keeps a merged corpus verifiable. A sealed `merged-views` export copies the view shards and writes `restricted-provenance.json` beside them. Ordinary Python training then needs that bundle alone. The provenance file stays outside actor inputs.

`literature-view-provenance/1` records the provenance schema, canonical dataset schema, training-view schema, eligibility contract, generator and engine identities, ruleset, memory, belief provider, RNG stream, source-manifest hash, split, declared view count, and one entry per represented game: `gameId`, `dealGroupId`, split, fingerprint and related-deal key. Games that contribute no exported records are omitted. Validation cross-checks those entries against the exported records and nested child provenance. The integrity hash covers the export manifest, referenced shard identities and declared checksums, the source-manifest hash, dataset and eligibility-contract versions, semantic version fields, split, view count and deal entries. The provenance file itself is excluded so the checksum is not circular. Matching checksums detect accidental or inconsistent edits. They do not establish authenticity against an adversary who can replace both content and checksums.

Resume compares the full restricted generation configuration, including split salt, roster, memory, waiting, thinking time, shards and versions, and requires the installed generator source hash. Worker count is not part of that identity. `corpus-verify`, merge and export may read a corpus whose recorded generator source hash is one of the documented compatible identities `1ce49104933d4c7889f7bf1781d1ba003dda826f588efffe481a04d23372ee9c` or `6b1f46a831dd3b717e619b39910b807e6c3659cdb2b7e7c9e81761652c1dd9d3`, provided every other semantic version field still matches. Those identities may be merged together. Source manifests and nested provenance keep their original hashes. Resume with updated merge tooling is rejected. Historical `replay` of a single dataset may warn when the installed engine differs.

Independent corpora may differ in namespace, requested target, worker count, output path, block size and shard layout. They must agree on ruleset, engine, generator semantics, RNG stream, memory, difficulty, roster and policy identifiers, belief provider, waiting, thinking time, timeout, transition limits and split salt. The designated two-machine production merge also requires one shared master seed and distinct namespaces. `--independent-seeds` preserves a separate independent-seed workflow.

A split export may contain empty blocks when a corpus block has no games in the requested split. The empty block must declare `views: 0` and list no nonempty shards. Training loaders still reject a required split that contains no records.

The previous 1,000-game pilot remains readable as `literature-dataset/2`. Its original views carry outdated eligibility flags, so export it again with commit `86f32ce` as described in [DATA_GENERATOR.md](DATA_GENERATOR.md#export-the-pilot-again). Later commits refuse a corpus from generator `0.5.0`. The pilot cannot be merged with production data: its versions differ, and that export has no restricted provenance.

## 12. Acceptance criteria

- Every row validates against its schema, and unknown fields fail.
- Every game replays to its recorded `finalHash`.
- Every derived table can be rebuilt byte-for-byte from `replays`.
- Actor inputs pass the isolation checks in [DATASET_EVALS.md](DATASET_EVALS.md).
- No deal group or deal fingerprint crosses a split.
- Truncated games are marked and carry no outcome targets.
- Coverage is reported per tag, provenance, policy and phase.
- Tactical estimates stay in the restricted sidecar and out of actor inputs.
- The tactical holdout shares no deal group or fingerprint with training data.
- All release gates pass before training starts.

## 13. Training compatibility

**Approved simulator contract.** The seven `literature-dataset/2` tables are canonical. Histories stay in `public_events` and `seat_events`. Each decision stores retained indices, not a repeated complete history.

**Approved adapter.** `literature-training-view/3` reconstructs actor inputs, targets and decision metadata from those tables. Metadata stays outside the actor input. It preserves remaining time, private events, partial-memory snapshots, deal groups, truncation and holdout exclusion.

**Approved intake.** [DATASET_CONTRACT.md](DATASET_CONTRACT.md) now requires `literature-training-view/3`. Training consumes ego-relative actor inputs. Splits isolate `dealGroupId`. Truncated outcomes stay `censored`. A silent conversion from `/2` to Python schema version 1 or view `/2` remains refused.

Imitation eligibility is contract `literature-imitation-eligibility/1`. Approved policy IDs are the current `heuristic-balanced/1`, `heuristic-cautious/1` and `heuristic-bold/1` identifiers, including the settings hash. An older `/3` export whose stored eligibility disagrees with this contract is rejected. Re-export it from the canonical `/2` tables. The records are not silently reinterpreted.
