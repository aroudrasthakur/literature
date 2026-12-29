# Literature — Dataset and Generator Evaluations

**Version:** 0.12 (Phase 6 distributed generation release gate)  
**Date:** 2026-12-29  
**Status:** The smoke and standard profiles run every check in section 3 for Phases 1 to 5. Distributed generation (resume, merge, portable paths and export) is covered by simulator tests, Python validation tests and a small two-corpus CLI release test. An extended profile does not exist. None of this replaces an evaluation of the production corpus, which needs approval after that corpus is written.  
**Related:** [DATASET.md](DATASET.md), [DATA_GENERATOR.md](DATA_GENERATOR.md), [TRAINING.md](TRAINING.md)

The labels **Approved**, **Default**, **Proposed** and **Deferred** are defined in [DATASET.md](DATASET.md) section 1.

## 1. Objective

Show that generated games are legal, reproducible, free of leaks and suitable for training. These checks add to the existing engine tests and evals. They do not replace them.

**Approved:** each check is built in the same phase as the feature it protects, not at the end.

## 2. Location and command

`evals/dataset` is an npm workspace beside `evals/game-engine`. It has one entry point, `evals/dataset/cli.ts`, which runs a profile, writes `<profile>.json` and `<profile>.md` to `evals/dataset/results/` (ignored by Git), and exits non-zero when a mandatory check fails or could not run.

```bash
npm run eval:dataset -- --profile smoke      # default
npm run eval:dataset -- --profile standard
```

`--profile` accepts only these two names. The checks also have unit tests, run by `npm run test:simulator`.

A skipped or missing check is reported as not run, never as passed.

## 3. Checks and when they arrive

| Check                                           | Phase  | Release gate              |
| ----------------------------------------------- | ------ | ------------------------- |
| Replay to the same final state, with invariants | 1      | Yes                       |
| Same output for any worker count                | 1      | Yes                       |
| Random stream tests                             | 1      | Yes                       |
| Schema validation, unknown fields rejected      | 2      | Yes                       |
| Information isolation                           | 2      | Yes                       |
| Split isolation                                 | 2      | Yes                       |
| Timing independence                             | 3      | Yes                       |
| Dispositions and expiry causes                  | 3      | Yes                       |
| Policy strength                                 | 3      | For imitation use         |
| Memory behaviour and forgetting isolation       | 4      | Yes                       |
| Scenario reachability and tag correctness       | 5      | Yes                       |
| Estimate metadata and counterexample balance    | 5      | For scenario use          |
| Truncation, coverage and quality statistics     | 3 to 6 | Limits set from the pilot |

## 4. Correctness checks

### 4.1 Replay and reproducibility

- Every command is accepted when replayed, and the final state hash matches.
- Invariants hold after every transition.
- Every derived table is rebuilt byte-for-byte from `replays`.
- The same versions and configuration produce the same checksums, in one worker or many.

Two guarantees are kept apart. **Replay** works from recorded commands with the recorded engine version. **Regeneration** from configuration also needs the same generator commit and Node version.

### 4.2 Schema

- Required fields, identifier formats, enum values and cross-table references are valid.
- Unknown fields and unknown versions fail.
- Nulls are allowed only where the schema says so. For example, `latestRequest` is null until the first request.
- No tensor shapes are checked. The dataset holds no tensors, and AI.md is not approved.

### 4.3 Information isolation

1. **Allowlist.** Actor bundles contain exactly the permitted fields.
2. **Hidden-card swap.** Take a decision and exchange cards between other seats so that the seat's whole history still holds. Author the new deal, replay the same commands and compare. The actor bundle must be byte-identical. If the replay diverges, the swap was not consistent and does not count.
3. **Future truncation.** Building the bundle from a game cut at the cursor gives the same bytes as building it from the full game.
4. **Planted leaks.** Deliberately add each of these to a copy and confirm the suite fails: seed in an ID, voter identity, a closing ballot, final hands, a later event, policy identity, scenario tag, truncation flag, another seat's private event, and a forgotten event. The suite (`PLANTED_LEAKS` in `checks/leaks.ts`) also plants an expiry cause, other seats' turns, the game length, a tactical estimate, a detector result, a holdout marker and an absolute seat.
5. **Metadata.** File names, shard numbers and row order carry no information about restricted fields.
6. **ID check.** IDs cannot be reproduced from public manifest values.

The leaks in item 4 are planted in rows, in the derivation or in the loader, whichever could contain them. Two more checks are included: changing any restricted metadata leaves the actor tables unchanged, and turning the table to other seats leaves a seat's input unchanged.

The swap test must report how many swaps it tried and accepted. Zero accepted swaps is a failure, not a pass. It picks swaps that public events have not ruled out, and adds probes in the short phases: set selection, assignment, teammate selection and the start of an endgame.

Policies are checked as well. Each policy is asked again with an input built only from the engine's observation and the seat's stored events. It must make the same decision with the same probability.

### 4.4 Timing

- Thinking times do not differ by policy, difficulty, provenance, hand content, number of legal actions, chosen action or later outcome, given the public phase and time remaining. Use permutation tests with a corrected threshold.
- Changing hidden cards without changing a seat's history leaves its thinking times unchanged.

The second point is shown more strongly than by swaps: every recorded time is recomputed from the stored `public_events` row and the timing stream, and must match exactly. The statistical test covers phases with one actor. In group phases the first seat to be ready acts, so recorded times are early by selection. It uses the exact variance under random pairing and fails above an absolute z of 4.

### 4.5 Memory

The evaluation itself checks the default rating, full retention at rating 100, and snapshots and capacity at rating 20 (`checks/memory.ts`). The simulator's unit tests cover the rest of this list.

- Difficulty 100 keeps every authorized event and never draws for forgetting.
- Changing the content of a forgotten event leaves the retained entries, snapshot and action unchanged.
- Discarding everything except `SeatMemoryState` and rebuilding gives the same snapshot.
- One event causes at most one eviction pass, including after a retry.
- Observed forgetting rates match the configured hazard within statistical limits.
- Separate tests cover age, reinforcement, personal relevance, capacity, settled sets and opponent-controlled sets.
- No hard conclusion is drawn across a gap where a transfer could have been forgotten.
- A forgotten identity that returns in a later snapshot is rejected.
- Policy observations omit `gameId`, `revision`, `phaseId` and absolute deadlines.
- Reconstructed actor inputs use the same retained events, `missingLater` values and confidence settings as the live policy.

### 4.6 Splits

- No deal group or normalised deal fingerprint appears in two splits.
- A team-swapped deal is related even when its rotational fingerprint differs. A related deal in two splits is rejected.
- Branches, rotations and memory variants stay with their parent.
- Adding games does not move existing games between splits.
- Split checks cover blocks, shards and multiple corpus directories. Stored splits stay authoritative.
- The tactical holdout is absent from every training input list.

### 4.7 Scenarios

- Each scenario replays from `initializeGame` and includes the acting seat's full authorized history.
- Tags match an independent check of their definition.
- `supported_sacrifice` requires an `information_set` estimate. An `actual_state` result alone must fail validation.
- Positive, negative and ambiguous counts are reported for each concept.

## 5. Statistical randomness

### 5.1 Tests

Use fixed test seeds so that results are repeatable. Run at least 20,000 deals through `initializeGame`.

| Statistic                               | Expected if uniform                    | Fail when                                   |
| --------------------------------------- | -------------------------------------- | ------------------------------------------- |
| Chi-squared per card, by seat           | 5 degrees of freedom, mean near 5      | Any card above 24.36 (1% over all 54 cards) |
| Starting player                         | 5 degrees of freedom                   | Above 20.52                                 |
| Starting player with first card's owner | 35 degrees of freedom                  | Above 66.62                                 |
| Same owner in neighbouring deals        | One in six                             | Absolute z above 4                          |
| Joint low-bit shuffle draws             | About 14,970 distinct values of 32,768 | Below 14,500                                |

Limits are a **Default**. The third and fifth rows matter because a weak generator can look fair one draw at a time and still produce few distinct shuffles. Stream independence is tested by correlating words across streams, seats and neighbouring indices.

A failure is investigated. It is not fixed by choosing another test seed.

### 5.2 Results

Measured on 2026-12-26 with the appendix script on Node 22.14.0, 20,000 deals each:

| Source                        | Mean per card | Highest card | Cards over 24.36 | Starter | Starter and owner | Neighbour z | Low-bit values |
| ----------------------------- | ------------: | -----------: | ---------------: | ------: | ----------------: | ----------: | -------------: |
| `sim-tape`                    |        732.99 |       5029.3 |               42 |    0.02 |           11372.1 |       -31.7 |             32 |
| `evals-tape`                  |        732.99 |       5029.3 |               42 |    0.02 |           11372.1 |       -31.7 |             32 |
| `sim-tape-hashed-seed`        |        739.04 |       5120.7 |               44 |    2.86 |           11575.8 |        17.4 |             32 |
| `candidate`                   |          4.90 |         16.8 |                0 |    7.44 |              32.5 |         1.6 |         14,938 |
| `candidate`, offset 1,000,000 |          5.02 |         16.1 |                0 |    9.12 |              34.0 |        -0.4 |         15,010 |
| `os-entropy`                  |          4.83 |         13.8 |                0 |    3.31 |              30.8 |         0.0 |         15,048 |

Every row is repeatable except `os-entropy`. The existing tapes fail even though their starting player looks perfectly even. The cause is explained in [DATA_GENERATOR.md](DATA_GENERATOR.md) section 4.1.

## 6. Dataset quality

Report overall and split by policy, provenance, difficulty and tag:

- Finished and truncated games, with reasons.
- Decisions, game length and action mix.
- Phases, dispositions and expiry causes reached.
- Win rate by team, seat and starting player, with intervals.
- Request success and declaration accuracy.
- Duplicate deals and duplicate games.

The current report gives wins by team, games won by the starting player and counts by policy. It does not yet give win rate by seat, intervals for these rates, or duplicate counts. `corpus-verify` and merge do reject duplicates.

### 6.1 Truncation

**Approved as provisional:** 1%, assessed for each policy type and scenario category. A low overall rate can hide a policy that rarely finishes. In probe runs with an 800-transition limit, one cautious heuristic was truncated in 14% of games and a bolder one in under 1%. The pilot sets the final limits.

### 6.2 Policy strength

The interval is a Wilson interval with one observation per deal. A deal's share of wins varies no more than a single game, so the interval is at least as wide as needed.

A policy may be used for imitation only after paired-deal, rotated-seat evaluation against fixed baselines, reported with intervals.

### 6.3 Admitting targeted data to ownership training

Train the same model with and without the targeted data. Compare log loss, Brier score and calibration on natural held-out games, by policy type. Admit the data only if natural calibration does not worsen beyond a margin set in advance.

## 7. Profiles

| Profile  | Use                           | Contents                                                                                                                    |
| -------- | ----------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| Smoke    | During development and in CI  | 100 natural games of the default mix, 100 random and 20 restless; all checks on a sample; planted leaks                     |
| Standard | Before merging generator work | 1,000 natural games of the default mix, 1,000 random and 50 restless; full replay, isolation, memory, splits and randomness |
| Extended | Before a dataset release      | Not implemented. Intended: mandatory correctness on the release corpus. Tactical annotation stays deferred.                 |

Game counts are a **Default** and are set in `evals/dataset/configurations`. Every report lists the extended tactical workload as `not_run` and not mandatory.

Tactical smoke evaluates at most 4 positions from 4 games, with at most 64 worlds and 2 replicates. Tactical standard evaluates at most 8 positions from 8 games, with the same world cap. The sampler budget is 20 seconds and 2,000,000 nodes. The extended tactical design is 40 positions, 64 worlds and 4 replicates, and is not executed as a release-scale workload. These runs are not production annotation. Experimental sidecar rows stay out of approved training targets.

The isolation audit uses every policy and a 10% waiting rate, so that votes, timeouts and truncated games are included. Accepted swaps are reported by phase.

Two coverage notes. Three teammates almost never stay silent at once, so a targeted pass with a test policy covers the automatic endgame lock. High waiting and overrun rates are used to reach the vote fallbacks. Those games are truncated by design, and the truncation limit does not apply to them.

## 8. Reports

Each run records the profile, versions, configuration, checks passed, failed and not run, coverage, quality statistics and runtime. Reports that may be shared contain no seeds. A report must also give restricted replay references for failed games; this is not implemented yet.

## 9. Release gates

Distributed generation also requires the targeted resume, merge, portable-path, checksum, empty-split and CLI release tests. Smoke and standard gameplay evaluations remain separate. A skipped evaluation is not a pass.

While production generation runs, run only the lightweight merge, provenance and export-completeness tests. Leave the full simulator and Python suites, corpus generation tests and production-scale verification until it finishes. Changes to merge tooling alone do not need the smoke or standard evaluation.

A dataset must not be used for training if any of these is true:

- A command is rejected on replay, a final hash differs, or an invariant fails.
- A derived table cannot be rebuilt.
- An isolation, timing or planted-leak check fails or did not run.
- A deal group or fingerprint crosses a split, or the tactical holdout appears in training inputs.
- A random stream test fails.
- A truncated game carries a winner or outcome target.
- A row fails its schema.
- A quality limit set after the pilot is exceeded without a recorded exception from the owner.

## Appendix: shuffle uniformity script

Save outside the repository and run from the repository root. It reads the engine and the two existing tape helpers, and writes nothing.

```bash
node --experimental-strip-types <path>/shuffle-uniformity.mjs <source> [games] [offset]
```

Sources: `sim-tape`, `evals-tape`, `sim-tape-hashed-seed`, `candidate`, `os-entropy`.

```js
import { createHash, randomBytes } from 'node:crypto'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

const load = (path) => import(pathToFileURL(resolve(path)).href)
const engine = await load('packages/game-engine/src/index.ts')
const sim = await load('packages/game-engine/sim/prng.ts')
const evals = await load('evals/game-engine/helpers/tape.ts')

const [name = 'candidate', games = '20000', offset = '0'] =
  process.argv.slice(2)
const N = Number(games)
const WORDS = 96
const MASTER = '00'.repeat(32) // fixed test seed, never used for a dataset

const sha = (...parts) => {
  const hash = createHash('sha256')
  for (const part of parts) hash.update(part)
  return hash.digest()
}
const split = (bytes) =>
  Array.from({ length: bytes.length / 4 }, (_, i) => bytes.readUInt32BE(i * 4))
const candidate = (index) => {
  const key = sha(`literature-rng/v1|${MASTER}|test|${index}|deal|-`)
  return Array.from({ length: WORDS / 8 }, (_, block) => {
    const counter = Buffer.alloc(8)
    counter.writeBigUInt64BE(BigInt(block))
    return split(sha(key, counter))
  }).flat()
}
const tapes = {
  'sim-tape': (seed) => sim.tapeFromSeed(seed, WORDS),
  'evals-tape': (seed) => evals.tapeFromSeed(seed, WORDS),
  'sim-tape-hashed-seed': (seed) =>
    sim.tapeFromSeed(split(sha(`seed/${seed}`))[0], WORDS),
  candidate,
  'os-entropy': () => split(randomBytes(WORDS * 4)),
}

const seats = ['A1', 'B1', 'A2', 'B2', 'A3', 'B3'].map((playerId, index) => ({
  playerId,
  teamId: playerId[0],
  seatIndex: index,
}))
const cards = engine.canonicalCardIds()
const grid = (rows) => Array.from({ length: rows }, () => Array(6).fill(0))
const cardSeat = grid(54)
const starters = Array(6).fill(0)
const starterByOwner = grid(6)
const lowBitDraws = new Set()
let previous = null
let same = 0

for (let i = 1; i <= N; i += 1) {
  const randomWords = tapes[name](Number(offset) + i)
  const { state } = engine.initializeGame(
    { gameId: 'uniformity', seats },
    { nowMs: 0, randomWords },
  )
  const owner = Array(54)
  state.hands.forEach((hand, seat) =>
    hand.cards.forEach((card) => (owner[cards.indexOf(card)] = seat)),
  )
  const starter = seats.findIndex(
    (seat) => seat.playerId === state.phase.activePlayerId,
  )
  owner.forEach((seat, card) => (cardSeat[card][seat] += 1))
  starters[starter] += 1
  starterByOwner[starter][owner[0]] += 1
  // Shuffle draws whose bounds are 32, 16, 8, 4 and 2.
  lowBitDraws.add(
    [32, 16, 8, 4, 2].map((bound) => randomWords[54 - bound] % bound).join(),
  )
  if (previous) same += owner.filter((s, c) => s === previous[c]).length
  previous = owner
}

const chi = (observed, expected) =>
  observed.reduce((sum, count) => sum + (count - expected) ** 2 / expected, 0)
const perCard = cardSeat.map((row) => chi(row, N / 6))
const pairs = 54 * (N - 1)
console.log(
  JSON.stringify({
    name,
    games: N,
    cardSeatMean: +(perCard.reduce((a, b) => a + b) / 54).toFixed(2),
    cardSeatMax: +Math.max(...perCard).toFixed(1),
    cardsOverLimit: perCard.filter((value) => value > 24.36).length,
    starter: +chi(starters, N / 6).toFixed(2),
    starterByOwner: +chi(starterByOwner.flat(), N / 36).toFixed(1),
    neighbourZ: +((same / pairs - 1 / 6) / Math.sqrt(5 / 36 / pairs)).toFixed(
      1,
    ),
    lowBitTuples: lowBitDraws.size,
  }),
)
```
