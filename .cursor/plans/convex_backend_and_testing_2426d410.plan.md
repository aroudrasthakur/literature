---
name: Convex Backend and Testing
overview: Build the Convex backend described in docs/CONVEX.md around the pure game engine, in thirteen gated milestones (B0A to B11). Each milestone is complete only when its correctness, privacy, concurrency and fault tests pass.
todos:
  - id: b0a-infrastructure
    content: "B0A: record D1-D13 in CONVEX.md, then prove versions, randomness, auth sessions, rollback, test sign-in and linking"
    status: pending
  - id: b0b-engine
    content: "B0B: verify engine bundling, state storage and one command in Convex (engine package exists; required before B3)"
    status: pending
  - id: b1-auth
    content: "B1: authentication, profiles and supported linking (or separate accounts) with authorization tests"
    status: pending
  - id: b2-lobby
    content: "B2: schema, rooms and lobby with host, readiness and join-race tests"
    status: pending
  - id: b3-commands
    content: "B3: atomic game start, command service, connection control, acknowledgments and private views with differential tests"
    status: pending
  - id: b4-timers
    content: "B4: logical clock and guarded deadlines with the timer boundary matrix"
    status: pending
  - id: b5-bots
    content: "B5: heuristic bots through the shared command path with failure tests"
    status: pending
  - id: b6-presence
    content: "B6: presence, shared grace, substitution and undecided ending with recovery tests"
    status: pending
  - id: b7-catchup
    content: "B7: sequential catch-up, bot pacing and atomic reclaim with race tests"
    status: pending
  - id: b8-results
    content: "B8: results, history, attribution and replayable dataset records"
    status: pending
  - id: b9-hardening
    content: "B9: full differential, property, fault, isolation, race, upgrade, resource and mutation suites"
    status: pending
  - id: b10-e2e-load
    content: "B10: six-client E2E and local load and soak runs"
    status: pending
  - id: b11-cloud-release
    content: "B11: capped isolated cloud smoke test and the definition of done"
    status: pending
isProject: false
---

# Convex Backend Implementation and Intensive Testing Plan

Base specification: [docs/CONVEX.md](docs/CONVEX.md). Rules authority: [docs/RULES.md](docs/RULES.md) v1.2. Engine contract: [docs/GAME_ENGINE.md](docs/GAME_ENGINE.md). Nothing here changes an approved specification.

## 1. Repository assessment

- **Backend:** `convex/` still holds only `_generated`, `README.md` and `tsconfig.json`. There is no schema, function or Convex test suite.
- **Engine:** `@literature/game-engine` exists at `packages/game-engine`, with host and client exports, engine tests, mutation checks and `evals/game-engine`. B0B still has to prove Convex bundling, storage and one command. Engine tests must keep passing before B3.
- **Workspaces and CI:** npm workspaces cover `packages/*` and `evals/*`. GitHub Actions already runs typecheck, lint, format, engine tests, smoke eval, extended simulation and build. Convex backend suites are not in CI yet.
- **Ruleset:** RULES.md is v1.2. Teammate selection and endgame idle each have a 30-second deadline, with timeout recovery. A4 is recorded in RULES.md. A2 is approved and implemented in the engine. The engine still exports ruleset id `literature-6p-v1.1` with version `1.2`; matches must pin both.
- **Node:** `package.json` and `.nvmrc` require Node 24 (`24.11.1`). This machine still runs 22.20. Upgrade before B0A.
- **Deployment:** the project uses an anonymous local Convex deployment, which is enough until the cloud smoke test in B11.
- **Documentation:** `docs/APP.md`, `docs/ROADMAP.md` and `docs/CONVEX.md` are present. ROADMAP.md still names RULES.md v1.1. CONVEX.md still says RULES.md is unchanged for A2. Neither document is changed by this plan without your approval.

### Decisions you made for this plan

- **D1 Shared grace.** A player who disconnects during a pause shares the existing 30 s window. The pause is never extended.
- **D2 All humans gone.** If every human is absent and no grace is left, the match ends **undecided**: no winner, engine state left as it was. It is not a win, a loss or a normal ending, and never affects ratings. This is an application outcome, not a game rule.
- **D3 Catch-up pacing.** While anyone is catching up, bot moves slow to a readable pace: 3 s at first, configurable and deadline-aware. No events are skipped.
- **D4 Account linking.** Link accounts only through a method Convex Auth supports. If there is none, Google and password accounts stay separate at first. We never merge credentials ourselves.
- **D5 Bot difficulty.** 0-100 is validated and stored, but does not change play yet.
- **D6 Test infrastructure.** Development, CI and load tests use the local backend. One small, capped, isolated cloud smoke test is required before production release.
- **D7 Email.** Resend is configured later. Development uses a safe local mechanism that never ships to production.
- **D8 Lobby host.** If the host leaves, the longest-present human becomes host. The room closes when no humans remain.
- **D9 Readiness.** Any seat or bot change clears all human readiness.
- **D10 One active match per account.**
- **D11 Undecided history.** Show the match and its score at that point. Never reveal remaining hands.
- **D12 Leaving a match** counts as a disconnection and follows the same grace rules.
- **D13 New device.** Taking over needs confirmation on the newly signed-in device.

D1-D3 settle open points in CONVEX.md sections 8.3, 9.2 and 18. D2 replaces its proposed "bots finish" default. All of these get recorded in CONVEX.md as the first step of B0A.

RULES.md v1.2 later settled the former idle-phase stall: teammate selection and endgame idle are timed, and timeout recovery is defined in the rules. The backend must schedule those deadlines and submit `TIMER_EXPIRED`; it must not invent a different recovery policy.

## 2. Architecture and milestones

```mermaid
flowchart LR
  Client["React client"] --> Public["Public functions"]
  Public --> Authz["Authorization"]
  Scheduler["Convex scheduler"] --> Internal["Internal functions"]
  Bot["Heuristic bot"] --> Internal
  Authz --> Command["Game command service"]
  Internal --> Command
  Command --> Engine["Pure engine"]
  Command --> DB[("Convex tables")]
  DB --> Projection["Per-seat projection"]
  Projection --> Client
```

### Design rules

- **One command path.** Humans, bots and timers all go through one `executeCommand` helper. It loads state, checks authority, calls `applyAction`, and writes state, receipt, events and schedules in one mutation.
- **Typed rejections.** Gameplay rejections return `{ status: "rejected", code }`. A thrown error rolls back everything, including rate-limit usage. Authentication failures throw `ConvexError` with a safe code.
- **Clock.** Store `wallAnchorMs`, `logicalAnchorMs` and `running` as in CONVEX.md 7.1. Queries never call `Date.now()`; they project at the persisted logical time. The client hides expired actions and the server rejects late ones.
- **Timers.** Every callback checks game, phase ID, `timerGeneration`, run state and due time. A callback never cancels its own job, because Convex rolls that back.
- **Overdue deadlines first.** Disconnect handling processes an already due game deadline before pausing, so disconnecting cannot rescue an expired phase.
- **Randomness.** Words are generated on the server, and those consumed are stored privately. B0A confirms whether `crypto.getRandomValues` works in a mutation. If not, an internal action prepares the words.
- **Presence.** Heartbeats write only the presence row. One guarded expiry job per lease reschedules itself, rather than one job per heartbeat.
- **Bot pacing (D3).** During catch-up, a bot move waits `min(gap, time left on the deadline - safety margin)`, never below zero. The gap is a server setting, 3,000 ms at first; the margin is a proposed 2,000 ms. Bot thinking time counts toward the gap. Humans are not slowed.
- **One active match (D10).** `users.activeGameId` is set at start and cleared at the ending, in those same mutations. `startGame` fails with `PLAYER_UNAVAILABLE` if any human already has one.

### Connection control

- Each successful `presence.connect` increments `gameSeats.connectionEpoch` and returns the new value only to that caller. `games.getView` never returns it, so an old tab cannot pick it up.
- `submitAction`, `heartbeat`, `leave`, event acknowledgments and every catch-up call must send it. The server compares it with the seat in the same transaction and returns `STALE_CONNECTION` on a mismatch. The acting account still comes from the session.
- `connectionEpoch` identifies the browser connection. `controllerEpoch` identifies whether the human or a bot controls the seat. Actions need both.
- A receipt lookup comes first, so an old tab retrying an accepted action gets its own receipt back but can never cause a new change.
- If another connection is live, `connect` returns `TAKEOVER_REQUIRED` until the new device confirms (D13). A refreshed tab sends its previous epoch and reconnects without a prompt.

### Event acknowledgment

The server knows what it sent and what was acknowledged. It cannot know what a person saw.

- Each human-owned seat has one `ackedThrough` value. It only moves forward and is never set by the client directly.
- Live play and catch-up use the same rule: the server offers the oldest unacknowledged event, one at a time, and accepts only that exact sequence. Repeating the last acknowledgment is a safe no-op. Skipped, future and older values are rejected.
- Catch-up starts at `ackedThrough + 1`. Acknowledged events can never be fetched again.
- **Accepted limit:** a modified client can withhold acknowledgments and later step through those events. It gets each one once, in order, and only events its seat was entitled to see. Track the unacknowledged backlog so abuse is visible.

### Undecided matches

- A connected human counts as present even while catching up. The match ends undecided only when no human is present and no grace is running. Test-only matches with six bots are exempt.
- If the last human has used their grace, a second disconnect ends the match once detected, about 15 s after contact is lost. This matters most for one human playing with five bots.
- The engine state stays unfinished. Only `games.runState` and `gameResults.outcome` say `undecided`; `winnerTeam` is null.
- Win, loss and rating code must handle `undecided` explicitly, with no default case that counts it as a loss.
- Dataset records mark it `terminated: false`, `truncated: true`, with a null reward, not zero.

### Account linking (D4)

B0A picks the first option Convex Auth supports:

1. **Automatic, both emails verified.** Google passes `emailVerified` to our `createUser` callback, which returns a user ID. We still need a supported way to find a user by verified email.
2. **Explicit linking** from an already signed-in session. I found no documented API for this.
3. **Separate accounts** at first, with a clear message to the user.

Google first and then password is the weaker direction: that callback receives an empty profile before the email is verified. An unverified email never links.

### Ruleset and schema versions

- Each match pins `rulesetVersion` and `engineStateVersion` at start.
- Any change to engine behavior needs a new version. The old version stays deployed until no active match uses it.
- Schema changes go in steps: allow both shapes, migrate, then remove the old one.

### Milestones

- **B0A Infrastructure compatibility:** versions, tools, authentication and runtime. No engine needed.
- **B0B Engine integration check:** bundling and one engine call from Convex. Needs the engine package.
- **B1 Authentication and profiles**
- **B2 Schema, rooms and lobby**
- **B3 Game start, command service, receipts, events and live views**
- **B4 Logical clock and deadlines**
- **B5 Heuristic bots**
- **B6 Presence, pause, substitution and undecided ending**
- **B7 Catch-up and reclaim**
- **B8 Results, history and dataset records**
- **B9 System hardening:** differential, property, fault, isolation and mutation suites
- **B10 Multi-client E2E, load and soak**
- **B11 Isolated cloud smoke test and release gate**

Order: B0A, B1 and B2 can run now. The engine package is already implemented. B0B still comes before B3 and must prove Convex can bundle and call that package.

Receipts and events move into B3, earlier than in CONVEX.md section 17, because the first accepted command must already be atomic with them.

## 3. Database schema design

Uniqueness is enforced by an indexed lookup and insert in the same mutation. Convex indexes do not enforce it.

- **`users`**: displayName, avatar, status, activeGameId or null, createdAt. The document ID is the auth user ID, so the proposed `authIdentityKey` is unnecessary. Email stays in the auth component.
- **`rooms`**: code, hostUserId, status, activeGameId, timestamps. Indexes `by_code`, `by_host_status`. Unique: code.
- **`roomMembers`**: roomId, userId or null, seatIndex, kind, ready, botDifficulty. Indexes `by_room`, `by_room_seat`, `by_room_user`, `by_user`. Unique: room and seat; room and user.
- **`games`**: roomId, engineState, rulesetVersion, engineStateVersion, clock, runState (`running`, `paused`, `finished`, `undecided`), pauseGeneration, pauseDeadlineMs, timerGeneration, timerJobId, eventSequence. Indexes `by_room`, `by_run_state`. Unique: one game per started room.
- **`gameSetups`**: gameId, roster, initial random words, initial logical time. Private. Index `by_game`.
- **`gameSeats`**: gameId, enginePlayerId, seatIndex, teamId, originalUserId or null, controllerKind, controllerEpoch, graceUsed, connectionEpoch, botConfig, deliveryTail. Indexes `by_game_seat`, `by_game_player`, `by_game_user`, `by_user`.
- **`presenceLeases`**: gameId, seatId, connectionEpoch, lastSeenAt, expiresAt, ackedThrough, jobId. Index `by_game_seat`. One row per human seat, kept across reconnects.
- **`gameActions`**: gameId, actorKey, actionId, payloadDigest, command, acceptedRevision, logicalTimeMs, randomWords, controller attribution. Indexes `by_game_actor_action`, `by_game_revision`. Unique: game, actor and action ID.
- **`gameEvents`**: gameId, sequence, revision, ordinal, type, privatePayload, logicalTimeMs, wallTimeMs, attribution. Index `by_game_sequence`. Unique: game and sequence.
- **`seatEvents`**: gameId, seatId, deliverySequence, sourceSequence, authorizedPayload. Index `by_game_seat_sequence`. Written only for seats with a human owner.
- **`gameCheckpoints`**: gameId, revision, engineState. Private. Index `by_game_revision`. Proposed every 50 revisions.
- **`catchupSessions`**: gameId, seatId, connectionEpoch, startSequence, status. Index `by_game_seat`. Progress is read from `ackedThrough`, not stored twice.
- **`botJobs`**: gameId, seatId, controllerEpoch, phaseId, revision, decisionKey, status, attempts, expiresAt. Indexes `by_decision_key`, `by_game_status`. Unique: decision key.
- **`gameResults`**: gameId, outcome (`win` or `undecided`), winnerTeam or null, scores, finishedAt, rulesetVersion, participants, controller segments. Index `by_game`. Unique: game.
- **`userGameHistory`**: userId, gameId, resultId, finishedAt, seat. Indexes `by_user_finished`, `by_user_game`. Unique: user and game.

`playerRatings` is deferred. `gameSetups`, `gameCheckpoints` and `catchupSessions` are additions to CONVEX.md section 5.1.

## 4. Function inventory

CONVEX.md names such as `rooms.create` require flat files like `convex/rooms.ts`, not the nested folders its section 14 shows. Shared logic goes in `convex/model/`.

- **Auth component exports in `convex/auth.ts`:** sign-up, sign-in, recovery, password and email change, Google start and complete, `signOut`, `refreshSession`, `isAuthenticated`.
- **Queries:** `users.me`, `rooms.get`, `games.getView`, `games.getNextEvent`, `catchup.getNext`, `results.get`, `results.listMine`.
- **Lobby mutations:** `users.updateProfile`, `rooms.create`, `joinByCode`, `leave`, `setReady`, `moveSeat`, `removeMember`, `configureBot`, `startGame`.
- **Match mutations:** `games.submitAction`, `games.acknowledgeEvent`, `presence.connect` (with confirmed takeover), `presence.heartbeat`, `presence.leave`, `catchup.acknowledge`, `catchup.complete`. Both acknowledgment functions share one helper.
- **Internal:** auth user-creation callbacks, `timers.expirePhase`, `presence.expireLease`, `presence.expireGrace`, `bots.plan`, `bots.infer`, `bots.commitAction`.
- **Public actions:** none in application code. A test fails if one appears without a matrix entry.

`submitAction` takes `{ gameId, actionId, expectedPhaseId, expectedRevision, controllerEpoch, connectionEpoch, action }`. This adds `connectionEpoch` to CONVEX.md 6.1. New error codes: `STALE_CONNECTION`, `TAKEOVER_REQUIRED`, `PLAYER_UNAVAILABLE`. Votes and volunteering may proceed after another ballot in the same phase; every other action needs the exact revision.

## 5. Testing architecture

### Tools

Versions below are **candidates**. I checked them against npm metadata only; none has been installed or run together. B0A re-checks every version, proves the set works, and records the exact versions in the lockfile. The same applies to `convex` 1.52.0, `@convex-dev/auth` 2.1.0, `@convex-dev/resend` 0.2.10 and `@convex-dev/rate-limiter` 0.5.0.

- **Vitest 5.1.2 with coverage-v8:** unit and backend tests. Supports Vite 8. The engine workspace already uses Vitest 5.1.2; Convex tests still need their own install and proof.
- **convex-test 0.0.76 with @edge-runtime/vm 5:** fast function tests with controlled time. It is a mock, so it never counts as proof of concurrency, authentication, subscription or scheduler behavior.
- **Local Convex backend:** real transactions, scheduler, subscriptions and limits. It has no time or randomness control.
- **fast-check 5.0.1:** generated command sequences with shrinking. Already used by the engine tests.
- **Playwright 1.66.1:** six isolated browser contexts.
- **Stryker 10.2.0:** mutation testing, if it works with the edge-runtime environment. The engine already runs Stryker; Convex mutation testing is still unproven.
- **Load driver:** a small Node program using the Convex clients. k6 and Artillery have no native Convex sync client that I know of; an HTTP-only test would miss subscriptions.
- **GitHub Actions:** already in use for engine CI. Convex backend jobs are still to be added.

### B0A questions: infrastructure, no engine needed

- Do all candidate versions install and run together on the required Node version?
- Is secure randomness available in mutations?
- Can convex-test represent a session that `getAuthUserId` accepts, or is a seeded auth component needed?
- Does convex-test roll back every write and schedule on an error, including nested calls?
- How do six test users sign in to a local backend without real email? Any test-only login must be absent from the production bundle, and CI must check that.
- Can Stryker run these tests?
- Which account-linking option in section 2 is supported, in each direction?
- Can a local backend be loaded with saved data, including auth component data, for migration and upgrade tests?

### B0B questions: engine integration

The engine package and its tests already exist. These questions remain open until Convex actually imports it.

- Does the Convex bundler resolve the engine's workspace exports, including `"."` and `"./client"`?
- Does engine state survive a database round trip unchanged, within document limits?
- Does one engine command run in a mutation well inside the 1 s limit?
- Is host-only engine code absent from the browser bundle?

### The nineteen layers

Environments: **U** plain Vitest, **M** convex-test mock, **L** local backend, **B** browsers on a local backend. Engine tests already exist and must keep passing. Every layer that touches gameplay needs those engine tests passing first, except where it touches only auth or lobby.

- **1 Unit** | clock, codes, digests, permission helpers, projections | U | every commit | B0A | all branches of critical helpers
- **2 Integration** | each function against the schema | M | every commit | schema | writes and return values exact
- **3 Engine-adapter contract** | adapter calls the engine faithfully | M | every commit | engine | result equals a direct engine call
- **4 Database consistency** | whole-database invariant checker | M, L | after every test action | schema | zero violations
- **5 Auth and authorization** | every matrix cell | M, with sessions on L | every PR | B1 | 100% of cells
- **6 State machine** | host states by operation | M | every PR | B4-B7 | every cell in section 8
- **7 Property-based** | generated room and match sequences | M | fixed seeds per PR, fresh nightly | B7 | no invariant failure
- **8 Concurrency** | race matrix with real clients | L | core per PR, full nightly | B3 | only listed outcomes
- **9 Scheduler** | real delivery, delay and staleness | M, L | M per PR, L nightly | B4 | one effect per deadline
- **10 Fault injection** | failures at each write and worker step | M, with process faults on L | every PR | B3 | no partial commit
- **11 Information isolation** | paired states and leak scan | M, L | every PR | B3 | paired outputs identical
- **12 Replay** | rebuild matches from stored records | M | every PR | B3 | final state identical
- **13 Multi-client E2E** | full user journeys | B | smoke per PR, full nightly | B8 | all journeys pass
- **14 Load** | expected use | L | manual | B10 | correctness holds, baseline saved
- **15 Stress** | find the breaking point | L | manual | load | fails safely and recovers
- **16 Soak** | long-run drift and leaks | L | manual | load | no orphan work or unexplained growth
- **17 Mutation** | prove tests detect defects | M | nightly or manual | B9 | all 18 seeded defects caught
- **18 Regression** | one test per fixed bug or failing seed | same as origin | every commit | none | permanent
- **19 Deployment smoke** | sign in, create, start, move | L, then isolated cloud | before release | B10 | passes on a fresh cloud deployment

### Additional targeted suites

- **Schema migration** | L | every PR that changes the schema, from B2
  - Load synthetic room, match, event and result records saved from each earlier schema, then deploy the new schema over them.
  - Accept: the deploy succeeds, or stops before changing anything; migrations can be rerun; no record is lost; the integrity checker passes.
- **Version compatibility** | M, L | every engine, ruleset or schema change, from B3
  - Start matches on the old version, pause them in every phase, upgrade, then finish them. Include timers and bot jobs scheduled before the upgrade.
  - Accept: old matches keep their pinned version and give the same results as without the upgrade. An unknown version fails safely, without changing the match.
- **Reactive delivery** | L | core case per PR, full nightly, from B3
  - Commit bursts of 2, 10 and 50 transitions while six clients subscribe, with slow clients, reconnects and lost acknowledgments.
  - Accept: views may skip intermediate revisions, but each seat receives every authorized event exactly in order with no gap. Views never go backward.
- **Resource exhaustion** | M with limits enabled, L | nightly, from B3
  - Exceed read, write, document and schedule limits; fail scheduling; flood actions; make a bot loop or fail forever.
  - Accept: the whole mutation rolls back, the match stays usable, at most one job is pending per bot decision, attempts are capped, and one match cannot starve another.
- **Undecided replay** | M | every PR, from B6
  - End matches undecided in every phase, including at 4-4, then replay and build dataset records.
  - Accept: never labeled a win, loss or normal ending; reward is null; ratings and win totals are unchanged; no hands are revealed.
- **Auth component upgrade** | L | every auth dependency change, from B1
  - Create password, Google-style and linked accounts with live sessions, save the data, upgrade, then reuse them.
  - Accept: the same user IDs, working sign-in and refresh, revoked sessions still revoked, and match membership intact. The first full run happens at the first upgrade; B1 creates the baseline.

### Differential testing

For each seed, run the same roster, tape, times and commands through the pure engine and through Convex. After every step compare:

- state, ownership, scores, phase and deadline
- all six observations and legal actions
- accepted or rejected, and the error code
- final result

Normalize only database IDs, creation times and host metadata, using an explicit list. Any other difference fails. A source check also fails if backend code changes hands, scores or phases outside the engine.

### Database integrity and atomicity

- **Checker:** detects duplicates and gaps in every unique key, missing references, invalid lifecycle or controller combinations, regressing revisions, generations and epochs, and jobs left active after an ending.
- **Fault points:** fail after state, receipt, event, seat event, result and scheduling. After each one the database and scheduled-job list must equal the snapshot taken before.
- Faults are injected with test mocks. Production code has no fault switches.

### Idempotency

- Same ID and payload returns the original receipt: repeated, from two sessions, concurrently, after a lost response, after a phase change, after the ending, or after a controller change.
- Same ID with a different payload returns `ACTION_ID_CONFLICT`.
- Same ID from another player or game is unrelated and reveals nothing.
- A rolled-back action leaves no receipt, so its retry runs normally.
- A human can retrieve their own receipts after substitution, but never the bot's.
- Each case checks that cards, declarations, awards, scores, ballots, events and timers changed at most once.

### Property sequences

- **Commands:** create, join, move, ready, start, legal and illegal actions, advance time, disconnect, reconnect, substitute, acknowledge, reclaim.
- **Invariants:** the integrity checker, all 22 engine invariants, at most one controller per seat, at most one grace per human, monotonic counters, no changes after an ending, and leak-free views.
- **Failures:** save the seed, shrunk sequence and versions as a regression fixture.

### Fault injection

- **Client and network:** dropped response, network loss, duplicate submission, session expiry mid-match.
- **Backend:** mutation failure, transaction retry, read and write limits, malformed stored event, engine `INVARIANT_VIOLATION`, delayed schedule.
- **Workers:** crash, restart, slow, malformed, illegal, duplicate and out-of-order bot replies; failed post-game job.
- **Expected:** no invented outcome, at most three bot attempts (proposed), and a committed result never changes.

### AI controllers

- Use mock agents and the heuristic bot only. No neural network.
- Permanent bots and substitutes have separate suites. Both see only `getPlayerObservation` and `getLegalActions`, and share no memory.
- Jobs are unique per decision. Stale replies change nothing. No bot acts during a pause or after an ending.

### Coverage

- Backend lines 90% and branches 85%.
- 100% of adapter branches, authorization cells, traceability entries, critical timer cases and controller transitions.
- Generated files are excluded. Any other exclusion needs a written reason.

## 6. Requirements traceability matrix

Format: **ID requirement** | module | unit | integration | edge cases | security | acceptance.

### RULES.md

The implemented engine tests hold rule-level unit tests under the same R IDs. These entries cover what Convex adds.

- **R1-R3 Configuration, seating, deck** | `model/start` | roster mapping | `startGame` | 5 seats, wrong teams | host only | engine receives the exact roster
- **R4 Initialization** | `model/start`, `randomness` | word generation | one game per start | short tape | tape never returned | 54 cards, nine per player
- **R5 Scoring** | `model/commands` | none; engine owns it | differential | fifth point | client scores ignored | equals engine
- **R6 Requests** | `games.submitAction` | input decoder | differential | last card, illegal card | uniform safe errors | rejection changes nothing
- **R7 Declarations** | `submitAction`, `timers` | input decoder | differential | deadline ties, empty teammate (A4) | drafts never stored | one award
- **R8 Complete set in one hand** | `submitAction` | none | differential | six-card hand | hand stays private | declaration remains available
- **R9 Empty hands** | `submitAction`, `timers` | none | teammate selection, disconnect there | 30 s deadline, timeout recovery | outgoing player only | equals engine
- **R10 Timers** | `model/clock`, `timers` | conversions | section 10 | exact deadline | no client time | one timeout effect
- **R11 Final stage** | `submitAction` | none | simultaneous initiations | no volunteers | holder list hidden | one locked set
- **R12 Voting** | `submitAction` | revision exception | concurrent ballots | split vote (A2), round 3 | other ballots hidden | one ballot each
- **R13 Information** | `model/projection` | allowlist | section 12 | every phase | core privacy rule | paired views identical
- **R14 Ending and reveal** | `model/ending` | none | terminal command | bot job in flight | reveal only after a win | nothing changes afterward
- **R15 Operations** | all match functions | permissions | section 7 | stale and duplicate | actor from session | all rows covered
- **R16 Invariants** | `model/commands` | checker | after every step | injected violation | details logged privately | failure rolls back
- **R17 Acceptance scenarios** | adapter | none | one Convex test per row | per row | per row | all rows pass
- **R18 Deferred policies** | see section 17 | none | none | none | none | none invented

### GAME_ENGINE.md

- **E1 Public API and safe export split** | engine import | import boundary | build | client import | host code absent from client bundle | build passes
- **E2 Commands, phase matrix, errors (5, 6)** | `model/commands` | error mapping | 81-cell replay | unknown codes | no private detail | 18 allowed, 63 rejected
- **E3 Events and public projection (7, 12)** | `model/events` | per event type | seat delivery | multi-event commands | allowlist | order preserved
- **E4 Time and scheduler contract (10)** | `model/clock` | arithmetic | section 10 | late callback | server time only | matches engine
- **E5 Randomness (11)** | `model/randomness` | range and count | fallback and retry | exhausted tape | never exposed | replay identical
- **E6 Convex contract (13)** | `model/commands` | none | atomicity and idempotency | transaction rerun | authorization first | single commit
- **E7 Simulation compatibility (15)** | exporter in tests | reconstruction | replay | checkpoint start | privileged labels separate | deterministic

### GAME_FLOWS.md

- **F1 Lifecycle and initialization (1, 2)** | `start`, `ending` | none | start to finish | first turn timeout | host start only | every state reached
- **F2 Normal turn and requests (3-5)** | `submitAction` | none | differential | illegal requests | legal actions private | every branch reached
- **F3 Declarations and settlement (6-9)** | `submitAction`, `timers` | none | differential | cancellation at zero | drafts private | every branch reached
- **F4 Voting (10-12)** | `submitAction`, `timers` | none | rounds 1-3 | missing ballots | ballots private | every branch reached
- **F5 Endgame (13, 14)** | `submitAction`, `timers` | none | full endgame | no volunteers, initiation timeout | pool private | every branch reached
- **F6 Timers and victory (15, 16)** | `timers`, `ending` | clock | section 10 | win on timeout | reveal timing | timers stop
- **F7 Atomic acceptance and races (17, 20)** | `commands` | none | section 9 | ties | authority rechecked | one winner per race
- **F8 Projection and no-history (18, 19)** | `projection` | allowlist | section 12 | rapid events | no history endpoint | only the latest request visible

### CONVEX.md and decisions

- **C1 Google and password accounts** | `auth`, `users` | callback | B1 suite | recovery, revoked session | default deny | protected calls need a live session
- **C2 Supported linking only (D4)** | `users` callbacks | linking rule | linking cases | unverified, reverse order | takeover prevention | links only through the B0A option, otherwise separate accounts
- **C3 Private rooms by code** | `rooms` | code generator | collision, join | normalization | rate limit, no listing | nonmember reads denied
- **C4 Host controls** | `rooms` | permissions | each operation | host leaves | no host power in match | lobby only
- **C5 Start conditions** | `rooms.startGame` | readiness | concurrent start | five seats, one unready | host only | exactly one game
- **C6 Single first grace** | `presence` | state machine | 30 s boundary | late joiner (D1) | no pause abuse | at most one per human
- **C7 AI substitution** | `presence`, `bots` | transitions | grace used | host, declarer, voter | epoch check | owner and hand unchanged
- **C8 Bots play during catch-up (D3)** | `bots`, `catchup` | pacing at 0, 3 and 10 s | new events | near deadline, slow bot, teammate-selection and endgame-idle deadlines | observation only | never misses a deadline by pacing
- **C9 Sequential catch-up** | `catchup` | cursor | section 11 | hundreds of events | own seat only | one event, in order, once
- **C10 Safe reclaim** | `catchup.complete` | transition | reclaim races | inference in flight | session check | one controller, timer unchanged
- **C11 Undecided ending (D2)** | `ending`, `presence` | rule | all humans absent | last human returns at boundary | no hands revealed | no winner, no later change
- **C12 Results and attribution** | `ending`, `results` | segments | win and undecided | duplicate ending | participants only | one result
- **C13 Indefinite retention** | logs | none | ordered records | large match | no public log access | no routine deletion
- **C14 Bot difficulty (D5)** | `rooms.configureBot` | range | persistence | -1, 101, 50.5 | host only | play identical at 0 and 100
- **C15 Abuse limits** | rate limiter | none | limits per function | reset time | limits survive rejection | documented limits enforced
- **C16 Connection control (D13)** | `presence`, `authorization` | epoch check | every protected match call | refresh, two tabs, takeover | old tab cannot act; epoch absent from views | only the current connection changes the match
- **C17 Acknowledgment** | `model/acknowledgment` | sequence rule | live and catch-up | repeat, skip, rewind, withheld | own seat only | moves forward only; acknowledged events never return
- **C18 One active match (D10)** | `rooms.startGame`, `ending` | none | start and ending | two rooms start together | rejection does not reveal the other match | at most one per account
- **C19 Host transfer and readiness (D8, D9)** | `rooms` | successor choice | leave and configure | tied join times, last human | old host loses control | one host; all readiness cleared
- **C20 Version pinning** | `commands`, schema | version check | upgrade suites | unknown version | none | active matches unaffected

### Not fully testable now

- **Real Google sign-in:** automated browsers are unreliable against it. Test the callback automatically and check the real flow manually.
- **Real email delivery:** needs a Resend account and a verified domain. Tested in B11.
- **Production throughput and cost at scale:** the local backend cannot show these, and the B11 cloud test is too small to.
- **What a player actually saw:** acknowledgments prove delivery handling, not attention.
- **Player conduct outside the app (RULES 13.3):** the server cannot observe it.
- **Browser background throttling across devices:** Playwright covers part of it; real phones need a manual check.
- **Account deletion and training consent:** no approved policy exists.

## 7. Endpoint authorization matrix

Everything not listed as allowed is denied. A test compares this list with the generated API, so a new public function fails until it is classified.

### By endpoint

- **Sign-up, sign-in, recovery and Google functions** | anyone, rate limited by the component where documented
- **Password and email change** | own live session and current password
- **`users.me`, `users.updateProfile`** | any signed-in user, own profile only
- **`rooms.create`, `rooms.joinByCode`** | any signed-in user with an active profile
- **`rooms.get`** | room members
- **`rooms.leave`, `rooms.setReady`** | member, own entry, lobby only
- **`rooms.moveSeat`, `removeMember`, `configureBot`, `startGame`** | current host, lobby only
- **`games.getView`** | original seat owner, own projection; no live view during catch-up
- **`games.submitAction`** | original owner who currently controls the seat, on the current connection
- **`games.getNextEvent`, `games.acknowledgeEvent`** | original owner who controls the seat, on the current connection
- **`presence.connect`** | original seat owner; confirmation needed to replace a live connection
- **`presence.heartbeat`, `presence.leave`** | original seat owner on the current connection
- **`catchup.*`** | original owner with the current catch-up session and connection
- **`results.get`** | participants after the match ends
- **`results.listMine`** | own rows only
- **All internal functions** | scheduler and server code only

### By identity

- **Anonymous; expired or revoked session** | auth functions only
- **Authenticated nonmember** | own profile, create, join, own results
- **Room member** | plus room view, own readiness and leaving
- **Host** | plus lobby controls; nothing extra once the match starts
- **Active player** | own view and phase-legal actions
- **Inactive player** | own view, plus votes or volunteering when legal
- **Teammate, opponent** | same as any participant; never another hand or ballot
- **Temporarily disconnected** | reconnect only
- **Reconnecting** | catch-up only
- **Human whose seat is AI-controlled** | reconnect, catch-up and reclaim; no actions
- **Internal bot worker** | its own job's observation and one proposed action

### Attack cases

- Forged user, seat, room, game or connection IDs, and IDs from another match
- Client claiming to be the system, or sending timer actions
- Old tab or device calling every match function after a takeover, with its old, a missing or a guessed connection epoch
- Host escalation, or a removed member retrying
- Invalid credentials; expired, revoked or recovered sessions
- **Linking:** verified password then Google; unverified password then Google; Google unverified; Google then password; changed email; two Google accounts; simultaneous first sign-ins
- `FORBIDDEN` responses must not reveal whether another match or seat exists

## 8. State-action compatibility matrix

### Engine phases

18 of 81 combinations are allowed. All others are rejected without change. This matches the engine matrix after ruleset v1.2.

- **question** | `REQUEST_CARD`, `START_DECLARATION`, `TIMER_EXPIRED`
- **set_selection** | `SELECT_SET`, `TIMER_EXPIRED`
- **assignment, normal** | `SUBMIT_DECLARATION`, `TIMER_EXPIRED`
- **assignment, endgame** | `SUBMIT_DECLARATION`, `TIMER_EXPIRED`
- **teammate_selection** | `SELECT_TEAMMATE`, `TIMER_EXPIRED`
- **turn_vote** | `CAST_VOTE`, `TIMER_EXPIRED`
- **endgame_idle** | `INITIATE_ENDGAME_VOTE`, `TIMER_EXPIRED`
- **endgame_vote** | `VOLUNTEER`, `CAST_VOTE`, `TIMER_EXPIRED`
- **finished** | none

### Host states

- **Lobby** | join, leave, ready, host controls, start | no match functions
- **Running** | player and bot commands, timers, presence, catch-up | no lobby changes
- **Paused** | connect, takeover, heartbeat, leave, event acknowledgment, lease and grace expiry, view | all gameplay rejected with `GAME_PAUSED`
- **Finished** | results, own receipts, final view | everything else rejected
- **Undecided** | results, own receipts | everything else rejected, including reclaim

### Seat controllers

- **Human** | acts for the seat | to Grace, or to Bot if grace is used
- **Grace** | nobody acts | to Human, or to Bot, or match becomes undecided
- **Bot** | bot acts | to CatchUp when the owner reconnects
- **CatchUp** | bot acts, owner acknowledges | to Human at the tail, or back to Bot
- **Permanent bot** | bot acts | never changes

## 9. Concurrency race matrix

Mock tests force each order. The local backend then runs both orders and true overlap with separate clients, repeated 100 times nightly. Every race retries both calls, checks the event order, generations and epochs, and runs the integrity checker.

- **1 Two joins, last seat** | one joins, the other gets `ROOM_FULL` | six unique members
- **2 Two starts** | one game; the other receives the same game or a safe rejection | one setup record
- **3 Two actions, one revision** | one accepted, one stale | revision advances once
- **4 Independent votes** | both count, unless the first resolves the vote | one ballot per voter
- **5 Request vs question timeout** | before the deadline the request wins; at or after it the timeout wins | never both
- **6 Declaration vs assignment timeout** | same rule | set awarded once
- **7 Majority vote vs round timeout** | same rule | one selected player
- **8 Two endgame initiations** | first locks its set | one locked set
- **9 Disconnect vs request** | request commits then pause, or pause then `GAME_PAUSED` | request happens at most once
- **10 Disconnect vs ending** | ending wins if first; if paused first, the action is rejected | no pause after an ending
- **11 Reconnect vs grace expiry** | before the boundary human returns; at or after it a bot takes over or the match is undecided | one resume
- **12 Reclaim vs bot action** | bot commits then reclaim rechecks its tail, or reclaim makes the bot stale | one controller
- **13 Catch-up completion vs new event** | completes at the old tail before the event, or returns `CATCHUP_NOT_COMPLETE` | no gap
- **14 Pause vs timer callback** | overdue deadline runs first, or the callback becomes stale | remaining time exact
- **15 Result vs duplicate ending** | second is a no-op | one result, one history row per user
- **16 Last reconnect vs undecided ending (added for D2)** | return before the boundary continues; otherwise ends | never both
- **17 Two devices connecting (added)** | latest confirmed takeover controls | older connection rejected
- **18 Old-tab action vs takeover (added)** | action commits first, or gets `STALE_CONNECTION` | no old-connection change after the takeover
- **19 Two acknowledgments, or one vs a new event (added)** | one advances and the repeat is a no-op; the new event stays pending | no gap, no rewind
- **20 Two rooms starting with the same player (added for D10)** | one starts, the other gets `PLAYER_UNAVAILABLE` | one active match
- **21 Teammate selection vs timeout (added for ruleset v1.2)** | before the deadline the selection wins; at or after it timeout recovery wins | never both
- **22 Endgame initiation vs timeout (added for ruleset v1.2)** | before the deadline the initiation wins; at or after it automatic lock wins | one locked set
- **23 Third ballot without a majority vs round timeout (A2)** | the third split ballot ends the round; a late timeout is stale | one round resolution

## 10. Timer boundary matrix

Run every row at -1 ms, exact and +1 ms with controlled time.

- **Question, 30 s** | 29,999 accepts play | 30,000 and 30,001 reject play and accept the timeout to a vote
- **Teammate selection, 30 s** | 29,999 accepts a selection | from 30,000 a random eligible teammate is chosen and announced as random
- **Endgame initiation, 30 s** | 29,999 accepts an initiation | from 30,000 the lowest-numbered eligible unresolved set is locked and voting starts
- **Set selection, 10 s** | 9,999 accepts a set | from 10,000 cancel and deduct from question time, or start a vote at zero
- **Assignment, 60 s** | 59,999 accepts | from 60,000 the opponents receive the set
- **Voting round, 60 s** | 59,999 accepts a ballot | from 60,000 next round, or random fallback after round 3. A2 also ends a round early when the third ballot leaves no majority
- **Grace, 30 s wall time** | 29,999 returns control | from 30,000 substitute, or undecided if no human is present

For each row where it applies, also test:

- callback early, late, obsolete and scheduled twice
- phase replaced before the callback arrives
- pause and resume, repeated pauses, and exact remaining time (12 s used, 18 s left)
- deadline already due when the disconnect is detected
- controller replaced mid-phase, with no timer reset
- match ended before the callback
- forged client time, which must have no effect
- finished matches, which must have no timer
- teammate-selection timeout recovery, including a disconnect at that deadline
- endgame-idle timeout recovery, including two clients initiating as the deadline arrives

The local backend repeats one real-time case per timer nightly. It proves delivery, not millisecond precision.

## 11. Disconnection and recovery matrix

Proposed technical values: heartbeat every 5 s, lease 15 s.

### Who disconnects

- **Active player, first time** | pause, exact time kept
- **Teammate or opponent, first time** | same pause; every role is treated alike
- **Host** | same as any player
- **Empty-handed player** | same; also test during teammate selection, including timeout recovery if the 30 s deadline expires while paused or after resume
- **Declarer** | locked set and remaining time kept; no draft transferred
- **Voter** | accepted ballot stays; bot may vote only if no ballot exists
- **Second player during a pause** | shares the deadline and uses their grace (D1)
- **Grace already used** | bot takes over at once; no new pause
- **All humans, grace running** | undecided at the deadline (D2)
- **Last human present, grace already used** | undecided as soon as the disconnect is detected, never a loss
- **Player chooses "leave"** | immediate disconnect, without waiting for the lease; same grace rules (D12)
- **Human returns early** | resumes when no waiting player remains; grace stays used

### How the connection changes

- **Refresh shorter than the lease** | reconnect without a pause
- **Browser close, network loss, throttled tab** | lease expiry decides
- **Heartbeat before expiry** | renews the lease
- **Heartbeat at or after expiry** | rejected; client must reconnect, and grace counts as used
- **Old connection** | cannot renew, act or mark the new one offline
- **Multiple tabs or another device** | one controlling connection; the new device must confirm (D13)

### Catch-up

- **0, 1 or hundreds of missed events** | same path; zero can complete immediately
- **Return before takeover** | no catch-up session
- **New events while catching up** | appended; completion waits
- **Repeated acknowledgment** | safe, no advance
- **Skipped, out-of-order, rewound or replayed** | rejected
- **Acknowledgments withheld during live play** | catch-up starts at the first unacknowledged event; each is shown once, forward only
- **Another player's session, or an older event** | denied without content
- **Disconnect again** | cursor kept, no new grace
- **Match ends during catch-up** | reclaim disabled, result available
- **Bot reply during reclaim** | rejected by epoch
- **Owner never finishes** | bot keeps the seat until the match ends

## 12. Information-isolation matrix

Recursively scan every response, error, subscription update and bot request for planted secret values.

- **Full engine state, other hands, card ownership** | never during play | all endpoints
- **Endgame eligibility and fallback pool** | never | views, errors, vote results
- **Other players' ballots** | never; totals only | views, catch-up, bot input
- **Declaration drafts** | not stored | views, handoff
- **Random words, shuffle, initial setup** | never | all endpoints, logs
- **Request history** | latest request, plus the single oldest unacknowledged event for that seat | views, live events, catch-up
- **Current connection epoch** | only to the connection that received it | views, errors
- **Another player's receipt** | never | `submitAction`
- **AI memory and reasoning** | never | catch-up, results
- **Email, session and auth identifiers** | own account only | rooms, games, results
- **Internal job IDs, epochs of other seats, stack traces** | never | views, errors
- **Other matches** | never | every ID argument
- **Remaining hands** | only after a win | final view; an undecided match never reveals them

**Paired-state tests:** swap hidden cards between two other players, keep everything the viewer may know the same, and require identical views, errors, legal actions, catch-up entries and bot inputs.

**Error check:** the local backend returns full error text, so test the structured error data there. Development deployments return full errors in the cloud too, so production redaction is checked right after the approved production deployment.

## 13. Test directory structure

The Convex bundler skips files with more than one dot, such as `rooms.test.ts`, but bundles ordinary helpers. Shared test code therefore lives outside `convex/`.

```text
convex/
  schema.ts  auth.ts  auth.config.ts  convex.config.ts
  users.ts  rooms.ts  games.ts  timers.ts
  presence.ts  catchup.ts  bots.ts  results.ts
  model/            # commands, clock, projection, authorization, events, ending
  tests/
    unit/  integration/  contract/  authorization/
    timers/  recovery/  isolation/  faults/  properties/  regression/
tests/
  support/          # validated fixtures, seeds, integrity checker, leak scanner
  local-backend/    # races, sessions, scheduler, reactive delivery, exhaustion
  upgrades/         # saved schema, engine and auth data, with upgrade tests
  cloud-smoke/      # capped pre-release test
  e2e/              # Playwright and a minimal harness page
  load/             # load, stress and soak profiles
```

Create each directory with its first test. Fixtures come from the engine and must pass `validateInvariants`; no hand-written game states. The harness page is excluded from the production build.

## 14. CI strategy

- **Every commit:** typecheck, lint, format, engine tests, unit, mock integration, contract, regression. Engine smoke eval and extended simulation already run in CI and stay required.
- **Every pull request:** the above plus build, authorization, state machine, timers, isolation, faults, fixed-seed properties, core local-backend races, one six-client smoke match, undecided replay, core reactive delivery and coverage.
- **When relevant files change:** schema migration, version compatibility and auth upgrade suites. These block the pull request.
- **Nightly:** fresh property seeds, every race repeated, real-time scheduler, full E2E, extended replay, seeded defects, full reactive delivery, resource exhaustion.
- **Manual:** Stryker, load, stress, soak.
- **Release:** all tiers plus the isolated cloud smoke test. It is started by hand and is never part of normal CI.

Planned commands, created with the first test that needs each one: `npm test`, `test:backend`, `test:local`, `test:e2e`, `test:properties`, `test:upgrades`, `test:mutation`, `test:load`, `test:cloud-smoke`.

Artifacts contain seeds, command types, codes and versions. Full failing states come only from synthetic matches, and tokens are removed. CI has no production credentials. A flaky failure is investigated, not hidden by retries.

## 15. Load and performance strategy

All profiles use the local backend and have fixed user, duration and request caps. Every profile above Smoke is started manually. The scripts refuse any non-local address.

- **Smoke** | 1 game, 6 players | every PR
- **Light** | 10 games, 60 players
- **Moderate** | 50 games, 300 players
- **Heavy** | 100 games, 600 players, if the machine can sustain it
- **Extended** | 500+ games, 3,000+ players | documented but not run under D6

**Scenarios:** lobby burst, steady play, simultaneous votes, timer burst, mass disconnect, mass catch-up, bot-only games, reconnect storm. Soak uses Light load for a duration agreed before the run.

**Metrics:** p50, p95 and p99 for mutations, queries, subscription updates, bots and catch-up; throughput, scheduler lag, transaction retries, database I/O, errors, storage growth and estimated usage.

**Pass rule:** no integrity, privacy or timer failure at any level. Speed thresholds wait for a baseline. Local results do not predict cloud performance.

### Isolated cloud smoke test

- **Where:** a separate, expiring Convex development deployment with its own keys, Google settings and synthetic accounts. Never production.
- **What:** real sign-up email, Google sign-in by hand, lobby, one six-client match, disconnect, catch-up, reclaim, undecided ending, results, and basic latency.
- **Proposed caps:** one match at a time, three in total, 50,000 function calls. Convex offers no cap that I have confirmed, so the driver counts its calls and stops itself. The usage page is checked afterward.
- **Afterward:** delete the deployment and its keys.
- **Needs from you:** a Convex account, Resend with a verified domain, and Google credentials.

### Cost warning

- Six players sending heartbeats every 5 s make 4,320 calls per hour per game.
- 100 games make 432,000 per hour, so heartbeats alone would pass Convex's 1 million monthly free calls in under 2.5 hours.
- The extended profile needs 3,000 connections, above the 1,000 allowed on the smallest cloud class.
- Live acknowledgments add up to six calls per event, on top of subscription updates. Measure this in B3.
- Revisit heartbeat frequency before launch.

### Mutation defects

The 15 you requested, plus three for the new rules. All 18 must be caught by a named test:

- **Authorization:** remove authentication; remove membership; remove epoch check
- **Flow:** remove phase guard; remove deduplication; remove pause check; remove ending check
- **Timers:** change `<` to `<=`; accept stale callbacks
- **Data:** score twice; split event writes from the transaction
- **Privacy:** expose a hand; return full history; allow cursor rewind
- **Control:** let human and bot both act
- **Added:** remove the connection check; count undecided as a loss; ignore the deadline in bot pacing

## 16. Milestone acceptance criteria

Every gate also requires typecheck, lint, the integrity checker, all earlier suites, and matrix entries for new functions.

- **B0A Infrastructure compatibility**
  - First step: record D1-D13 in `CONVEX.md`.
  - Tests: one small proof per B0A question in section 5.
  - Negative and edge: thrown nested mutation, version mismatch, expired session.
  - Concurrency and security: two real clients writing the same record; no test login in the production bundle.
  - Accept: versions proven and locked; linking option chosen; any failed assumption brought back to you before B1.
  - Verify: `npx convex dev --once`, `npm test`
- **B0B Engine integration check**
  - Requires: `@literature/game-engine` tests passing. The package is already implemented; this milestone proves Convex can bundle and call it.
  - Tests: one small proof per B0B question in section 5.
  - Negative and edge: missing export, short random tape, invalid stored state.
  - Concurrency and security: a rerun transaction gives one result; no host code in the browser bundle.
  - Accept: every answer recorded before B3 starts.
  - Verify: `npx convex dev --once`, `npm test`, `npm run build`
- **B1 Authentication and profiles**
  - Tests: sign-up, sign-in, sign-out, recovery, Google callback, linking cases, profile updates.
  - Negative and edge: bad credentials, expired link, unverified email, revoked session.
  - Concurrency and security: simultaneous first sign-ins; default deny everywhere.
  - Accept: C1 and C2 pass locally; any linking limit documented; auth upgrade baseline saved. Real email waits for B11.
  - Verify: `npm run test:backend`, `npm run test:local`, `npm run test:upgrades`
- **B2 Rooms and lobby**
  - Tests: create, join, move, ready, bots, remove, leave, start checks.
  - Negative and edge: full room, bad code, collision, wrong difficulty, unready player.
  - Concurrency and security: race 1; simultaneous host departures; host escalation; code guessing limits.
  - Accept: C3, C4, C14 and C19 pass; start validation is ready for B3; first schema data saved for migration tests.
  - Verify: `npm run test:backend`, `npm run test:local`, `npm run test:upgrades`
- **B3 Commands and views**
  - Tests: atomic start, 81-cell matrix, differential games, receipts, events, projections.
  - Negative and edge: stale revision, changed payload, malformed input, short tape.
  - Concurrency and security: races 2, 3, 4, 8, 17, 18, 19 and 20; six atomicity points; isolation pairs. Basic `presence.connect` and live acknowledgment are built here, because actions depend on them.
  - Accept: C5, C16, C17 (live), C18 and C20 pass; reactive delivery and resource suites pass; no unexplained divergence over the fixed seeds; replay identical.
  - Verify: `npm run test:backend`, `npm run test:local`, `npm run test:upgrades`
- **B4 Clock and timers**
  - Tests: six gameplay timer rows in section 10, including teammate selection and endgame initiation.
  - Negative and edge: early, late, stale and duplicate callbacks; time never runs backward.
  - Concurrency and security: races 5, 6, 7, 21, 22 and 23; forged client time.
  - Accept: one effect per deadline; no timer after an ending.
  - Verify: `npm run test:backend`, `npm run test:local`
- **B5 Bots**
  - Tests: six-bot matches, permanent bots, retries, identical play at every difficulty.
  - Negative and edge: illegal, slow, crashed and duplicate replies; runaway bot jobs.
  - Concurrency and security: stale job after a phase change; observation-only input.
  - Accept: seeded games run legally to an ending or a declared step limit. Ruleset v1.2 removes the idle stall in teammate selection and endgame idle; there is still no overall match time limit.
  - Verify: `npm run test:backend`, `npm run test:properties`
- **B6 Presence, pause and substitution**
  - Tests: sections 10 (grace) and 11 (disconnection).
  - Negative and edge: stale heartbeat, late joiner, second disconnect, all humans absent.
  - Concurrency and security: races 9, 10, 11, 14 and 16, plus 17 and 18 again during a pause; no pause abuse.
  - Accept: C6, C7 and C11 pass; undecided replay passes; remaining time exact.
  - Verify: `npm run test:backend`, `npm run test:local`
- **B7 Catch-up and reclaim**
  - Tests: catch-up rows in section 11, and pacing.
  - Negative and edge: skip, rewind, replay, disconnect again, ending mid-way.
  - Concurrency and security: races 12, 13 and 19; withheld acknowledgments; other seats' events.
  - Accept: C8, C9, C10 and C17 pass with 500 missed events; pacing never causes a missed deadline.
  - Verify: `npm run test:backend`, `npm run test:local`
- **B8 Results and dataset records**
  - Tests: win, undecided, history pages, controller segments, replay from start and checkpoint.
  - Dataset: rebuild observation, legal actions, chosen action, event, identities, difficulty, next observation, reward and outcome. Undecided matches are marked truncated with a null reward. Privileged labels stay separate. No export feature or human-data training is enabled.
  - Negative and edge: result before ending, duplicate ending, failed later job.
  - Concurrency and security: race 15; participants only.
  - Accept: C12 and C13 pass; replay is identical.
  - Verify: `npm run test:backend`
- **B9 Hardening**
  - Tests: full differential, property, fault, isolation, race, upgrade, resource and mutation suites.
  - Negative and edge: every fault in section 5.
  - Concurrency and security: all 23 races repeated; every authorization cell.
  - Accept: coverage targets met, all 18 defects caught, no unexplained surviving critical mutant.
  - Verify: `npm run test:properties`, `npm run test:upgrades`, `npm run test:mutation`
- **B10 End to end, load and soak**
  - Tests: six humans; mixed game; one human with five bots; disconnect, catch-up and reclaim; load and soak.
  - Security: one browser cannot read another's data; harness and test login absent from production.
  - Accept: every journey passes locally and load results are saved.
  - Verify: `npm run test:e2e`, `npm run test:load`
- **B11 Cloud smoke test and release gate**
  - Requires: your cloud, email and Google accounts, and Q12 answered.
  - Tests: the cloud smoke list in section 15.
  - Negative and edge: denied nonmember, expired link, old tab after takeover.
  - Concurrency and security: races 1, 3 and 18 on the cloud; separate keys; no test login deployed.
  - Accept: passes within the caps, and the definition of done below is met.
  - Verify: `npm run test:cloud-smoke`

### Definition of done

- Every confirmed requirement has a passing test or a listed reason it cannot be tested.
- Every matrix row in sections 7 to 12 is automated or marked manual.
- No duplicate, partial, unauthorized or post-ending change in any suite.
- Differential and replay suites show no unexplained difference.
- Coverage and mutation targets are met.
- Full matches pass with six independent clients, including recovery.
- Load results are saved, with their local-only limits stated.
- Migration, version, reactive, resource, undecided and auth upgrade suites pass.
- The isolated cloud smoke test passes.
- No open critical or high-severity defect.
- Production deployment still needs your separate approval.

## 17. Outstanding questions requiring approval

Q1-Q8, Q10, Q11, Q13 and Q15 are answered and appear above as D1-D13. Q9 is answered by RULES.md v1.2. These remain:

- **Q12, before public release: privacy.** Account deletion, privacy notice, and consent for using human games in training.
- **Q14, documentation only.** A4 is recorded in RULES.md. A2 is approved, implemented in the engine, and recorded in GAME_ENGINE.md. CONVEX.md 1.2 still says RULES.md is unchanged for A2. The backend follows the engine. Updating RULES.md or CONVEX.md to spell out A2 still needs your approval; it does not block B0A-B5.
- **Q16, before B6: leaving and the one-match limit.** D10 and D12 together mean a player who leaves cannot start another match until the first one ends, because they can still return to it. Recommended: keep this at first. The alternative is a permanent "abandon" option that gives up the seat.
- **Q17, before B11: cloud test caps.** Confirm three matches and 50,000 function calls in total.
