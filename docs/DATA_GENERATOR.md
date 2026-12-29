# Literature — Synthetic Data Generator

**Version:** 0.12 (Phase 6 distributed generation release gate)  
**Date:** 2026-12-28  
**Status:** Generator `0.6.0`. Training consumes `literature-training-view/3`. Corpus generation accepts either a game count or a player-action target. Resume, merge, export and portable validation are release-gated. Writing the one-million-record corpus still needs owner approval.  
**Related:** [DATASET.md](DATASET.md), [DATASET_EVALS.md](DATASET_EVALS.md), [TRAINING_sam.md](TRAINING_sam.md), [AI.md](AI.md) (unapproved draft)

The labels **Approved**, **Default**, **Proposed** and **Deferred** are defined in [DATASET.md](DATASET.md) section 1.

## 1. Objective and limits

Produce synthetic Literature games offline by driving the existing `@literature/game-engine` package.

- Do not write a second rules implementation or change the engine.
- Do not use Convex, external language models or neural networks in the initial generator.
- Do not wait in real time.

## 2. Location

**Approved.** `packages/simulator` holds the generator and `evals/dataset` holds its evaluations. Both match the existing npm workspace patterns.

```text
packages/simulator/src/
  rng/         named random streams
  runner/      game loop, logical clock, worker pool
  agents/      random and heuristic policies, card reasoning; later scripted
  record/      row schemas, table derivation, splits, writers, dataset check
  memory/      evidence store, belief providers, forgetting
  scenarios/   later: detectors, authored deals, branching, estimates
  loader/      allowlisted actor loader, training join (reference implementation)
  cli.ts
evals/dataset/
  checks/  configurations/  findings/  fixtures/  tests/  results/
```

`agents/` and `memory/` may import only `@literature/game-engine/client`, enforced by lint. That entry has no `GameState` or transition functions. The same kind of rule keeps the actor loader away from the host entry, files and globals. Scenario code that needs hidden state stays in `scenarios/`.

## 3. Game loop

1. Create the initial state with `initializeGame`.
2. Find the seats that may act from the public phase.
3. Give each a thinking time from its timing stream.
4. At the earliest time, build that seat's observation with `getPlayerObservation` and invoke its policy.
5. Apply the action with `applyAction`, record the transition and update every seat's memory.
6. If no seat acts before `getCurrentDeadline`, advance the clock to it and submit `TIMER_EXPIRED`.
7. Stop at `isGameFinished`, or mark the game truncated at the transition limit.

A policy's action is checked by the engine. A rejected action from a policy that chose from `legalActions` is a generator fault: discard the game and fail the run.

Existing simulators always ask seats in the same order, so the lowest seat always acts first in votes and in the endgame. The generator must not repeat that.

## 4. Randomness

### 4.1 Finding: existing simulator tapes are biased

`tapeFromSeed` in `packages/game-engine/sim/prng.ts` and `evals/game-engine/helpers/tape.ts` use the same 32-bit linear congruential generator. Results over 20,000 deals, all dealt by the real `initializeGame`:

| Tape source                        | Mean chi-squared per card (about 5 expected) | Cards over limit (of 54) | Distinct low-bit draw tuples (about 14,970 expected) |
| ---------------------------------- | -------------------------------------------- | ------------------------ | ---------------------------------------------------- |
| Existing simulator tape            | 732.99                                       | 42                       | 32                                                   |
| Existing eval tape                 | 732.99                                       | 42                       | 32                                                   |
| Same generator, well-mixed seeds   | 739.04                                       | 44                       | 32                                                   |
| Proposed streams (two seed ranges) | 4.90 and 5.02                                | 0                        | 14,938 and 15,010                                    |
| Operating-system entropy (control) | 4.83                                         | 0                        | 15,048                                               |

**Cause.** The engine maps a word to a bound with a remainder. For bounds of 2, 4, 8, 16 and 32 that uses only the word's lowest bits, and in this generator the lowest five bits depend only on the lowest five bits of the seed. Those five shuffle draws therefore take 32 joint values instead of 32,768.

**What this means.**

- The engine is not at fault. Its rejection sampling gives uniform deals from uniform words.
- Choosing seeds differently does not help, as the third row shows.
- Engine correctness results from these simulators still stand, but the variety of deals they covered is narrower than their game counts suggest.
- The existing utilities are unchanged. Fixing them needs separate approval. See [shuffle-bias.md](../evals/dataset/findings/shuffle-bias.md).

The test is reproducible: see [DATASET_EVALS.md](DATASET_EVALS.md) section 5 and its appendix.

### 4.2 Named streams

**Approved:** a statistically validated, seeded generator with independent streams, built as SHA-256 in counter mode with `node:crypto`. It adds no dependency. An independent Python implementation produces the test vectors in `evals/dataset/fixtures`.

```text
key      = SHA-256("literature-rng/v1|<masterSeedHex>|<corpus>/<scope>|<index>|<stream>|<seat or ->")
block(c) = SHA-256(key || uint64_be(c))        -> eight big-endian uint32 words
c        = position * 2^32 + subPosition * 2^8 + block
```

| Stream     | Scope      | Block position                         | Used for                            |
| ---------- | ---------- | -------------------------------------- | ----------------------------------- |
| `deal`     | Deal       | Sequential                             | Shuffle and starting player         |
| `fallback` | Game       | Engine revision                        | Words passed to `applyAction`       |
| `policy`   | Game, seat | Decision number                        | Policy choices                      |
| `order`    | Game       | Engine revision                        | Ties between equal submission times |
| `timing`   | Game, seat | Engine revision                        | Thinking times, overruns            |
| `wait`     | Game, seat | Decision number                        | Configured waiting                  |
| `memory`   | Game, seat | Event index, then retained event index | Forgetting                          |
| `roster`   | Game       | Sequential                             | Policy and difficulty assignment    |
| `id`       | Game       | Block 0, first 128 bits                | Opaque IDs                          |

- The corpus name gives each corpus, including the tactical holdout, its own namespace.
- The master seed is 256 random bits written as hex. A short number would let anyone recover the seed from an ID by guessing.
- Positions are tied to events, not to how many draws came before. One extra draw in one place cannot shift another, and branches of a game stay comparable.
- Bounded integers use the same rejection sampling as the engine.
- Results must not depend on worker count or scheduling.

## 5. Logical time

**Approved:** seeded thinking times on a deterministic logical clock. The existing simulators advance time only at deadlines, so remaining time never varies when a seat acts.

Thinking time is drawn **before** the observation is built, and the policy sees the observation at its submission time. After any accepted action, every seat that can still act draws a new thinking time from that moment.

To keep time from carrying private information, the distribution:

- Depends only on the public phase kind and the public time remaining.
- Is the same for every policy, difficulty, seat and scenario. Different speeds would identify a policy.
- Never depends on the hand, the number of legal actions, the chosen action, confidence, compute time or hidden state.

Sampling uses integer lookup tables. `Math.exp` and `Math.log` may differ between JavaScript versions.

A draw picks a quantile of a fixed log-normal shape, stored as 34 integers and stretched to the minimum, median and maximum of the phase. An overrun uses the same stream at a separate position. `scheduleSeats` takes only the public view, the time, the settings and the streams, so nothing private can reach it.

| Phase                | Median | Range within the phase limit |
| -------------------- | ------ | ---------------------------- |
| `question`           | 6,000  | 500 to 27,000 ms             |
| `set_selection`      | 3,000  | 500 to 9,000 ms              |
| `assignment`         | 15,000 | 1,000 to 54,000 ms           |
| `teammate_selection` | 5,000  | 500 to 27,000 ms             |
| Voting               | 8,000  | 500 to 54,000 ms             |
| `endgame_idle`       | 6,000  | 500 to 27,000 ms             |

These values are a **Default**. When less time remains than the range allows, scale the range to the remaining time. Overruns are drawn separately at 1% (**Default**).

A later human-like model in which hard decisions take longer would be a real signal at the table. It is **Deferred** and would need its own dataset version.

## 6. Waiting

`WAIT` and the other dispositions are defined in [DATASET.md](DATASET.md) section 6.

- In phases with one actor, `WAIT` holds until the deadline.
- In voting and endgame phases, `WAIT` holds until the next public event, when the seat may reconsider.
- Initial policies wait at a configured rate (`waitPerMille`): 1% in single-actor phases and 5% in voting and endgame phases (**Default**). The draw does not look at the hand or at what the policy would do.
- A heuristic also waits by choice in one position: it has voted, or cannot yet vote, and has no reason to volunteer.
- A learned policy may later wait for strategic reasons, as a human could.

In probe runs, prompt heuristic agents never reached a question timeout or turn vote. Configured waits and overruns are how natural games reach those phases.

## 7. Policies

| Policy    | Information         | Purpose                                                             |
| --------- | ------------------- | ------------------------------------------------------------------- |
| Random    | Authorized          | Diversity and baseline. Never an imitation target                   |
| Heuristic | Authorized + memory | Competent play at several skill settings                            |
| Scripted  | Declared per script | Scenario construction. Marked `privileged` if it reads hidden state |
| Trained   | Authorized + memory | **Deferred**                                                        |

Policies receive a `PlayerObservation`, their own memory and their own random stream. They get no seed, provenance, tag, opponent identity or engine state.

The memory holds the public events and the seat's own private events, in the form that `public_events` and `seat_events` store them, without times. Rating 100 keeps every authorized event. Lower ratings forget by the versioned hazard and capacity rules. Heuristics rebuild beliefs from whatever remains, using the current hand and the visible latest request first.

### 7.1 Heuristics

**Card reasoning.** Every card movement is public, so with a complete memory a card of unknown location has not moved since the deal. A failed request rules out both players for good, a requester must hold another card of the set, and hand sizes are public. Following these facts places many cards exactly. The rest get estimated chances, fitted to the hand sizes and to the known holdings. The estimates are not calibrated probabilities.

**Choices.**

- **Request:** the chance of success, worth more in a set the team nearly holds, less the cost of handing over the turn. That cost grows with the cards the target could then take.
- **Declare:** when the best assignment of a held set is likely enough. The bar falls with the events since the last settled set, half as fast when the opponents have four points.
- **Assign:** the likeliest owners that fit the hand sizes.
- **Teammate and turn votes:** the seat that could take most from the opponents. In a vote, the seat joins a candidate who already has a ballot.
- **Endgame:** start with the surest set, volunteer when nobody has or when nearly certain, and vote for the largest estimated holder.

Near-equal requests are drawn by integer weights, so the recorded probability is exact.

| Policy               | Reasoning                                  | Style                                             |
| -------------------- | ------------------------------------------ | ------------------------------------------------- |
| `heuristic-balanced` | Full                                       | Declares at 0.85, falling to 0.4                  |
| `heuristic-cautious` | Full                                       | Declares at 0.98, falling to 0.5; guards the turn |
| `heuristic-bold`     | Full                                       | Declares at 0.5, falling to 0.25; risks the turn  |
| `heuristic-basic`    | Request results and hand sizes, no further | As balanced, with looser choices                  |

The policy ID holds the name, version and a hash of the settings. Weights are a **Default**, tuned on a corpus that no evaluation uses.

### 7.2 Rosters

`rosterMix` lists kinds of table with weights. `teams` gives one policy to each team, with sides drawn from the `roster` stream; `seats` draws every seat separately. The default mix is 30% balanced against itself, 10% each for cautious, bold and basic against themselves, 30% mixed heuristics, 5% balanced against random and 5% random (**Default**). It is restricted, so it appears only in the restricted manifest.

### 7.3 Strength

Each deal is played twice with the two teams' policies exchanged. With one policy per team, these are all the distinct seat rotations. The deal is the unit of the 95% interval, and a truncated game counts as not won. Results are in the completed evaluation report, `evals/dataset/results`.

**Heuristics must make progress.** The rules allow endless requesting. In probe runs, a policy that declared only at 95% confidence hit an 800-transition limit in 14% of games; at 60% it was under 1%. Policies must lower their declaration threshold using observable progress, such as events since the last settled set. Do not add a rule to end games.

## 8. Memory

### 8.1 Approach

**Approved.** One TypeScript implementation serves the generator, evaluation and later inference. Python reads its output and does not reimplement it.

This implements the memory architecture in AI.md in stages. It does not replace it.

| Version | Belief provider                                                          | Status                                                  |
| ------- | ------------------------------------------------------------------------ | ------------------------------------------------------- |
| V1      | Deterministic symbolic deduction with heuristic confidence and relevance | Implemented as the Phase 4 experimental defaults        |
| V2      | Neural ownership beliefs and confidence-aware memory                     | **Deferred**. The V1 interface must accept it unchanged |

The experimental initial-hand prior stays enabled. **Approved** on 2026-12-28. Phase 4 measured a negligible log-loss difference with and without it. Removing the prior remains a separate decision. Tests may still disable it.

### 8.2 Interface

**Proposed.** The store never calls a provider. It receives a finished snapshot, so a V2 provider can run in another process without changing the store.

```ts
interface RetainedEntry {
  readonly eventIndex: number
  readonly evidence: AuthorizedEvidence // from public_events or own seat_events
}

interface SeatMemoryState {
  readonly configId: string
  readonly lastEventIndex: number
  readonly entries: readonly RetainedEntry[]
}

interface BeliefSnapshot {
  readonly providerId: string
  readonly providerVersion: string
  readonly constraints: OwnershipConstraints // 54 x 6: confirmed, possible, impossible
  readonly ownership: OwnershipEstimate | null // 54 x 6, with a calibrated flag
  readonly setControl: readonly SetControl[] // status, plus joint probability or null
  readonly entryConfidence: readonly EntryConfidence[]
}

interface BeliefProvider {
  readonly id: string
  readonly version: string
  reconstruct(input: {
    readonly observation: PlayerObservation
    readonly retained: readonly RetainedEntry[]
  }): Promise<BeliefSnapshot>
}

function recordEvidence(
  state: SeatMemoryState,
  evidence: AuthorizedEvidence,
): SeatMemoryState

function forget(
  state: SeatMemoryState,
  observation: PlayerObservation,
  preliminary: BeliefSnapshot,
  config: MemoryConfig,
  draws: MemoryDraws,
): SeatMemoryState
```

For each authorized event, per seat:

1. `recordEvidence` adds the event once.
2. The provider reconstructs beliefs from the observation and retained entries.
3. `forget` runs one eviction pass.
4. If anything was evicted, the provider reconstructs from the survivors. Otherwise the first snapshot is used.
5. The snapshot is discarded after use.

### 8.3 Guarantees

**Approved.**

- Each seat's memory is independent.
- `SeatMemoryState` is the only thing that persists between events. Beliefs, confidence, relationship strengths, reinforcement counts and set summaries are recomputed from retained entries every time.
- `lastEventIndex` is a plain position used to skip duplicates. It says nothing about forgotten content.
- Difficulty 100 keeps every authorized event and skips hazard, capacity and confidence decay.
- Policies receive the snapshot and current observation only. Diagnostics about evictions go to restricted output.
- Own hand, public view and legal actions are always available, whatever has been forgotten. That includes `latestRequest` while it remains on the table.

**Gaps weaken conclusions.** With complete memory, a failed request proves that both players lacked the card until a later public transfer. With a forgotten event in between, a transfer may have been missed. Below difficulty 100, an old exclusion or transfer is a hard constraint only if no later event is missing. Otherwise it is evidence with reduced confidence.

### 8.4 V1 formulas

**Approved experimental V1 defaults.** The owner approved these formulas for Phase 4. Stage 5.0 repaired the implementation without redesigning them. All inputs are retained evidence and the current observation. The strategic multiplier drops to 1 only when the opponents have four points or the set is locked. Confidence uses the configured half-life and cap, default 24 and 0.98.

For retained entry `i`, with `d = rating / 100`, `a` = events since it was observed, and `u` = events since the newest retained evidence in the same set:

| Term                  | Definition                                                                                                                                                                                                   |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Intensity             | `lambda(d) = 0.08 * (1 - d)^1.5`, so `lambda(1) = 0`                                                                                                                                                         |
| Age factor            | `a / (a + 16)`                                                                                                                                                                                               |
| Set inactivity factor | `u / (u + 12)`                                                                                                                                                                                               |
| Personal relevance    | 0.5 if the seat was requester or target, plus 0.5 if it holds a card in the set                                                                                                                              |
| Set activity          | `min(1, n / 3)`, where `n` counts other retained same-set events from the last 12                                                                                                                            |
| Information gain      | `(without - with) / (without - 1)`: seats possible for the card without and with this entry. 0 if `without` is 1                                                                                             |
| Reinforcement         | `1 - exp(-sum over other entries j of relationship(i, j) * 2^(-age(j) / 16))`                                                                                                                                |
| Event salience        | 1.0 for a transfer or settled set, 0.5 for a failed request, 0.3 otherwise                                                                                                                                   |
| Event type factor     | 1.5 for a failed request, 1.0 otherwise                                                                                                                                                                      |
| Epsilon               | 0.05                                                                                                                                                                                                         |
| Strategic multiplier  | 2 for a settled set, 2.5 for a proven opponent-controlled set, 1.5 for a suspected one, otherwise 1. The proven and suspected values fall back to 1 when the opponents have four points or the set is locked |
| Confidence            | `min(0.98, 2^(-(1 - d) * a / 24))` with the configured cap and half-life                                                                                                                                     |
| Capacity              | Interpolated on a log scale through AI.md's values: 8, 16, 32, 64 and 256 at 0, 25, 50, 75 and 99                                                                                                            |

Importance is the approved three-term V1 formula, not the five-term AI.md hypothesis:

```text
importance = 0.4 * relevance + 0.3 * claimValue + 0.3 * reinforcement
```

`relationship` uses the configured strength table. The hazard is:

```text
hazard = lambda(d) * (1 - importance + epsilon)
       * (1 + age / (age + 16)) * (1 + inactivity / (inactivity + 12))
       * eventTypeFactor * strategicMultiplier
P(forget) = 1 - exp(-hazard)
```

After the random pass, evict the entries with the highest `hazard / lambda(d)` until within capacity, oldest first on ties.

**Suspected control.** Proof needs an unbroken history, so below difficulty 100 it is rare. If only proof counted, V1 would almost never apply the opponent-controlled rule. V1 therefore calls a set suspected when its retained evidence, taken at face value, places all six cards with opponents. This is a heuristic, not a probability. The AI.md thresholds of 95% and 99% apply only to V2 with a calibrated joint estimate.

Trial of the hazard and capacity rules on request events from 40 heuristic games, for one seat. The trial left out suspected control and confidence:

| Rating | Capacity | Average held | Kept after 5 events | After 15 | After 30 | After 60 |
| ------ | -------- | ------------ | ------------------- | -------- | -------- | -------- |
| 0      | 8        | 7.4          | 49%                 | 15%      | 3%       | 0%       |
| 25     | 16       | 13.6         | 74%                 | 37%      | 12%      | 2%       |
| 50     | 32       | 22.1         | 88%                 | 64%      | 33%      | 7%       |
| 75     | 64       | 34.2         | 96%                 | 85%      | 62%      | 26%      |
| 90     | 152      | 50.1         | 99%                 | 95%      | 87%      | 63%      |
| 99     | 256      | 66.6         | 100%                | 100%     | 99%      | 98%      |
| 100    | None     | 67.8         | 100%                | 100%     | 100%     | 100%     |

The order is sensible, but nothing here shows that it feels human or that strength follows rating. Halving or doubling 0.08 moved retention at age 15 for rating 50 to 73% or 44%.

### 8.5 Python and V2

- Supervised training reads `retainedEvents` and rebuilds inputs from `public_events` and `seat_events`.
- V1 and V2 forget different things. A game played by a memory-limited V1 agent cannot be relabelled as V2 behaviour. Its actions belong to the V1 memory that produced them.
- The full history is always stored, so belief training data can be produced for a new memory version without replaying policies.

## 9. Tactical scenarios

### 9.1 Reachable by construction

**Approved.** Every training scenario starts at `initializeGame` and includes its full command history. Hand-built states, such as those in `evals/game-engine/helpers/states.ts`, are not used: they are not proven reachable and have no history.

1. **Mining.** Run detectors over natural games. In 2,000 probe games, 60% contained a structurally possible sacrifice and 7% contained the 4–3 case described in AI.md.
2. **Authored deals.** Choose the random words so that `initializeGame` produces a wanted deal. This reproduced 500 of 500 random target deals exactly.
3. **Branching.** Replay a recorded game to a decision, then continue with a different legal action.

A scenario is accepted only if its command history replays from initialization, its deal group is recorded, and the acting seat's authorized history is complete. Scripts that read hidden state are marked `privileged`.

### 9.2 Possible is not beneficial

| Tag                   | Requirement                                                                                                                                    |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `possible_sacrifice`  | A legal incorrect declaration would not give the opponents a fifth point. Under the current rules the declarer keeps the turn if cards remain. |
| `supported_sacrifice` | The information-set estimate favours it over the best tested alternative, with a confidence interval above the margin                          |
| `harmful_sacrifice`   | The information-set estimate is against it, with an interval below the margin                                                                  |
| `ambiguous_sacrifice` | The interval overlaps the margin                                                                                                               |

Default margin: 2 percentage points of win rate. A result whose interval stays inside the margin is ambiguous. A result below +2 is not automatically harmful.

The V1 estimator is `clustered-paired/1`. Compatible deals are equally weighted. Continuation replicates on the same deal are not extra ownership samples. Exhaustive enumeration removes deal-sampling uncertainty. Identical outcomes from a few stochastic replicates do not prove certainty: a zero observed variance is replaced by the floor `1/(R+1)`. That floor is a conservative stand-in for unidentified continuation noise. It is not a calibrated coverage guarantee. Intervals use a Student-t critical value. Multiple candidates use a Bonferroni correction. A comparison with fewer than 8 finished pairs is inconclusive. Truncated continuations are censored with world-equal bounds, then widened by the continuation uncertainty. Censoring bounds and statistical intervals are distinct. Win-probability differences lie in `[-1, 1]`. The statistical interval is computed first; reported bounds are then intersected with that support. Invalid, NaN or infinite inputs are rejected. The practical margin remains 2 percentage points.

### 9.3 Two kinds of estimate

| `conditioning`    | Method                                                                                   | May support                             |
| ----------------- | ---------------------------------------------------------------------------------------- | --------------------------------------- |
| `actual_state`    | Continue from the true hidden cards                                                      | Debugging and variance checks only      |
| `information_set` | Sample other deals consistent with everything the seat has seen, then continue from each | Positive, negative and ambiguous labels |

A sampled deal is consistent only if replaying the public transcript from it reproduces the same public events and the same observations for that seat. Continuations use policies that see only their own seat's information, with common random numbers across alternatives.

Limits to record with every estimate:

- Uniformly sampled consistent deals ignore that some hands make the observed actions more likely. The estimate is approximate.
- Results depend on the continuation policies. Record them.
- An action that succeeds in the actual hidden state is not thereby a good decision, and no action is labelled optimal.

Restricted V1 tactical evaluation accepts rating 100 only, opening-deal sampling, and selected positions whose enumeration completed. Incomplete enumeration and ambiguous private histories stay ineligible for counterfactual tactical labels. Those positions may still be used for ordinary authorized gameplay training. Early and middle-game coverage remains limited.

A single `START_DECLARATION` is not a complete declaration strategy. When a declaration is evaluated as a plan, set selection and ownership assignment use only the actor's authorized observation and memory. Sampled hidden ownership is not consulted. Under the current rules the declarer keeps the turn after a declaration if cards remain, so a sacrifice that depends on handing the turn to a teammate is not a legal consequence.

Possible later improvements, not implemented in V1: Markov chain Monte Carlo over deals, sequential importance sampling, and additional constraint solvers. Unsupported positions must not be filled with an approximate belief of zero or with a full-memory estimate.

## 10. Configuration and commands

Configuration will cover: master seed, corpus name, game count, roster mix, difficulty distribution, provenance mix, transition limit, timing and waiting settings, memory configuration, worker count, output directory, split salt and schema version. Worker count and output directory must not affect the data.

Phases 1 to 3 implement corpus, games, roster mix, transition limit, start time, waiting and overrun rates, thinking-time ranges, shard count and split salt, with `generate`, `replay` and `stats` commands; see the [simulator README](../packages/simulator/README.md). `scenarios` arrives with its phase. Validation and evaluation have one entry point, in `evals/dataset`.

Production generation uses `corpus`, not a single `generate` directory. Specify either `--games` or `--player-actions`. Player-action mode counts `ACT` rows from the behavior table, keeps complete blocks, and may overshoot. Resume uses the same seed, corpus namespace, configuration and game-index range plus `--resume`. A finished corpus resumes without writing extra games. Write the output outside the repository and OneDrive. The production seed stays in the restricted corpus manifest.

Independent machines use the same master seed and distinct corpus namespaces. Keep the production tree together:

```text
C:\literature-production\
  pc1\
  pc2\
  merged\
  merged-views\
```

After each corpus verifies, combine them without copying the canonical tables:

```powershell
npm run simulate -- corpus-verify --in C:\literature-production\pc1 --workers 2
npm run simulate -- corpus-verify --in C:\literature-production\pc2 --workers 2
npm run simulate -- corpus-merge --out C:\literature-production\merged --workers 2 C:\literature-production\pc1 C:\literature-production\pc2
npm run simulate -- corpus-verify --in C:\literature-production\merged --workers 2
npm run simulate -- export-views --in C:\literature-production\merged --out C:\literature-production\merged-views --split all
```

`merge-views` combines already exported training-view directories. Both commands refuse duplicate sources, incompatible versions, incompatible generation settings, corrupted manifests, missing provenance and equivalent deals. The default `corpus-merge` requires one shared master seed. A failed merge or export does not publish a completion manifest and does not delete an existing destination manifest. Export re-verifies the merged sources, checks completeness against the canonical ACT selection, and refuses a corpus that changed after the merge.

A merge must be written beside its sources or in a folder above them. Readers accept references only inside the folder that holds the merge, so any other layout is refused.

A failed merge, export or resume leaves existing datasets as they were:

- The output must be empty or absent, and outside every source.
- Work happens in a temporary directory owned by that invocation. Cleanup removes only that temporary directory.
- `--resume` keeps the corpus manifest and each damaged block until a verified replacement exists.

### Use one commit from generation to export

Resume compares the exact source of the engine and of `packages/simulator/src` with the source that generated the corpus. Even a changed comment is a difference. Line endings are not. `corpus-verify`, merge and export may also read a corpus whose recorded generator source hash is one of the documented compatible identities `1ce49104933d4c7889f7bf1781d1ba003dda826f588efffe481a04d23372ee9c` or `6b1f46a831dd3b717e619b39910b807e6c3659cdb2b7e7c9e81761652c1dd9d3`, provided every other semantic version field still matches. Those two identities may be merged with each other. Each source keeps its original hash.

1. Merge every planned simulator change before generation starts.
2. Check out the same commit on both machines. `git rev-parse HEAD` must match, and `git status --short` must be empty.
3. Record that commit with the corpus, and use it for resume. Use a separate worktree if development continues.

Training may use a later commit, because Python checks the exported views and not the simulator source.

### Export the pilot again

The pilot was generated by `0.5.0`. The current code refuses to export it, and its original commit writes outdated eligibility flags. Commit `86f32ce` has the current flags and still accepts the pilot. Export only reads the pilot tables, so no game is generated.

```powershell
git worktree add ..\literature-pilot-export 86f32ce
cd ..\literature-pilot-export
npm ci
npm run simulate -- export-views --in <pilot corpus> --out <new empty folder outside OneDrive> --split all
```

Then return to the current checkout and validate the result from `ml/`:

```powershell
python -m literature_ai.data.validate_views <new folder>
```

Expect 91,660 imitation-eligible records instead of the earlier 96,344. Remove the worktree with `git worktree remove ..\literature-pilot-export`.

Player-action mode counts `ACT` rows only. The last block is kept whole, so the corpus may overshoot. Blocks before the final block must still be below the target. Resume regenerates only missing or invalid blocks. A completed corpus resumes without writing extra games.

Recommended production settings: one shared 256-bit seed, distinct immutable namespaces, memory rating 100, the existing default policy mixture, block size 250, and ACT targets of 400,000 on PC 1 and 600,000 on PC 2. Do not reassign stored splits to force an exact 80/10/10 ratio.

## 11. Implementation plan

Every phase includes its own validation. Each needs approval to start.

| Phase | Scope                                                                                      |
| ----- | ------------------------------------------------------------------------------------------ |
| 0     | These four documents                                                                       |
| 1     | Workspace setup, random streams, runner, random policy, `replays`, replay check            |
| 2     | Public projection, seat events, remaining tables, actor loader, isolation and split checks |
| 3     | Logical time, waiting, dispositions, full-memory heuristic policies                        |
| 4     | Memory V1 and mixed-strength games                                                         |
| 5     | Scenarios: mining, authored deals, branching and estimates                                 |
| 6     | Export, full eval profiles and a 1,000-game pilot                                          |

Memory now comes before scenarios, because some scenarios depend on forgetting.

**Phase 1 is accepted when** (all met on 2026-12-26):

- Existing engine tests and evals pass on Node 24, recorded before any change.
- Stream test vectors match in TypeScript and Python, and deals pass the uniformity tests.
- One and eight workers produce identical bytes.
- Every game replays to the same final hash, with no invariant violations.
- Lint blocks host engine imports from `agents/`.

**Phase 2 is accepted when** (all met on 2026-12-26):

- Every table is rebuilt byte-for-byte from `replays`.
- Swapping hidden cards consistently with a seat's history leaves its actor inputs byte-identical.
- Each planted leak in the eval suite is caught.
- Initial hand plus public events reproduces every recorded hand.
- No deal group or fingerprint crosses a split.

**Phase 3 is accepted when** (all met on 2026-12-27):

- Thinking times show no dependence on hidden or private information.
- Every phase and every disposition occurs, and each expiry has a cause.
- The heuristic beats random play with a 95% interval, over paired deals and rotated seats.
- Truncation is reported by policy and is within the provisional limit.

**Phase 4 is accepted when:**

- The section 8.4 formulas have been approved.
- Difficulty 100 retains every authorized event.
- Changing a forgotten event leaves the snapshot and chosen action unchanged.
- Retention matches the configured hazard within statistical limits, and each named behaviour has a test.
- A stub external provider works without changes to the store.

Stage 5.0 repaired correctness defects found after the first Phase 4 implementation: partial-belief crashes, impossible ownership, difficulty assignment, unused confidence settings, the opponent-only strategic rule, stale control claims, snapshot resurrection, and the policy observation. Rating 100 remains the default. Lower-rating truncation and difficulty-strength calibration are still outstanding. They do not block rating-100 tactical work. They must be resolved or explicitly qualified before production mixed-difficulty generation. A higher memory rating is not evidence of stronger play.

**Phase 5 is accepted when:**

- Every scenario replays from initialization with complete authorized history.
- Every tactical concept has positive, negative and ambiguous examples, or the gap is reported.
- Tags match their definitions, and estimates record conditioning, policies, sample size and interval.
- The tactical holdout shares no deal with training data.

**Phase 6 is accepted when:**

- All release gates pass on the pilot.
- Size, speed and truncation are measured, and limits are proposed from those measurements.
- The owner reviews the pilot before any larger run.

## 12. Environment

The repository requires Node 24 or later and pins 24.11.1 in `.nvmrc` and `.node-version`. From the repository root:

```bash
nvm install 24.11.1     # or: fnm install 24.11.1
nvm use 24.11.1         # or: fnm use 24.11.1
node --version
npm ci
```

Baseline checks to run before Phase 1 changes anything:

```bash
npm run typecheck
npm run lint
npm run format:check
npm test
npm run test -w @literature/game-engine-evals
npm run eval:game-engine -- --profile smoke
npm run eval:game-engine -- --profile standard
npm run test:extended
npm run build
```

All of these passed on Node 24.11.1 before Phase 1 changed anything, except `format:check`, which fails on `docs/AI.md`. On Windows with `core.autocrlf=true` it also flags every checked-out file, because of line endings; `npx prettier --check . --end-of-line auto` shows the real failures.

Probe figures in this document came from Node 22.14.0. The shuffle figures are identical on Node 24.11.1; the probe heuristic ran at 30 and 46 games/s there.

## 13. Deferred

Trained policies, the V2 belief provider, a Python bridge for reinforcement learning, Parquet, human gameplay, language-model players, and production difficulty calibration.
