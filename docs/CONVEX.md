# Literature: Convex Backend Architecture and Technical Specification

**Version:** 0.1  
**Status:** Implemented for authentication, rooms, gameplay, presence, catch-up, heuristic bots and results. Section 1.1 lists the decisions the owner confirmed. Section 18 lists technical defaults that still need the owner's review. Neural inference, player ratings and production deployment are future work.  
**Path:** `docs/CONVEX.md`  
**Related specifications:** [RULES.md](RULES.md), [GAME_ENGINE.md](GAME_ENGINE.md), [GAME_FLOWS.md](GAME_FLOWS.md), [ARCHITECTURE.md](ARCHITECTURE.md), [AI.md](AI.md) (AI-generated, unapproved proposal)

## 1. Purpose and scope

Convex is the sole application backend, authoritative persistence layer and real-time synchronization mechanism for Literature. The pure TypeScript engine remains the sole implementation of the game rules.

This document specifies account authentication, rooms, teams, lobby management, gameplay mutations, timer scheduling, private observations, player presence, pause and recovery, AI seat control, reconnect catch-up, persistence, post-game results and backend testing.

The application backend does not train neural networks or implement a second game engine. A future inference worker may run the trained policy but cannot own game state or determine outcomes.

### 1.1 Confirmed product decisions

| Decision                    | Confirmed requirement                                                                                                                                |
| --------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| Accounts                    | Authentication required from the initial multiplayer release                                                                                         |
| Authentication methods      | Google OAuth and email/password                                                                                                                      |
| Auth provider               | Convex Auth v2, selected under the owner's delegation as the option with the lowest separate-provider cost                                           |
| Rooms                       | Private rooms accessed by shareable room code                                                                                                        |
| Host                        | Can configure teams, seating, AI seats and AI difficulties, remove lobby members, and start when all six seats are occupied and all humans are ready |
| Disconnect                  | Pause gameplay for up to 30 seconds on a player's first disconnection                                                                                |
| Continued absence           | Substitute the absent human with an AI controller                                                                                                    |
| Subsequent disconnects      | No additional grace pause for the same player in that match                                                                                          |
| Multiple disconnects        | Cancel the match immediately when a second human is detected offline                                                                                 |
| Cancelled match             | No winner; scores are unused; the room and match are closed                                                                                          |
| Reconnection after takeover | AI continues playing while the human catches up; return control at a safe action boundary                                                            |
| Catch-up                    | Show only missed authorized events, one at a time                                                                                                    |
| Catch-up starvation         | If the human never catches up, the substitute bot keeps playing                                                                                      |
| Substitute bot memory       | The bot keeps only information that seat was allowed to know: own hand, public events, and later authorized events                                   |
| Initial replacement bot     | Heuristic bot until the neural model is available                                                                                                    |
| History                     | Retain completed games and private event logs indefinitely, subject to separately approved deletion and privacy policies                             |
| AI integration              | Define interfaces now; neural training and deployment come later                                                                                     |

The existing ruleset is `literature-6p-v1.1`: six alternating seats, two teams of three, 54 cards, nine sets, first team to five points. Timers are 30 seconds per question, 30 seconds for teammate selection, 30 seconds for endgame initiation, 10 seconds for declaration set selection, 60 seconds for assignments and 60 seconds per voting round, with three unresolved voting rounds before fallback.

The 30-second disconnect grace period is **not** a game question timer. It is a separate application-level wall-clock policy.

### 1.2 Precedence and unresolved changes

- Confirmed gameplay rules in RULES.md take precedence over engine and backend implementation details.
- GAME_ENGINE.md defines the deterministic engine contract; the Convex adapter must not bypass it.
- Pause/resume and reconnect catch-up are confirmed application behavior. They use a host-clock adapter (section 7) and a narrowly scoped exception to the no-history rule for missed events only (section 9).
- **A2 (approved 2026-12-25):** a voting round ends as soon as all three ballots are in without a majority. Rounds 1 and 2 start the next round with a fresh 60 seconds, and round 3 goes to random fallback. With missing ballots the round still runs to its deadline. RULES.md is unchanged; GAME_ENGINE.md records the decision.
- AI.md is still a draft; no neural architecture is a dependency of this implementation.
- Multi-disconnect cancellation is confirmed: cancel immediately when a second human is detected offline, with no winner. Other forfeit, abandonment, spectator, ranked matchmaking, or rematch rules remain unspecified. Do not fabricate a winner if a match cannot continue.

## 2. System architecture

```mermaid
flowchart TD
    UI["React / TypeScript / Vite"]
    AUTH["Convex Auth v2"]
    subgraph CX["Convex application backend"]
        A["Authenticated public queries and mutations"]
        L["Room and lobby services"]
        G["Game command service"]
        C["Presence and controller leases"]
        T["Logical clock and scheduler"]
        R["Private catch-up service"]
        B["Bot orchestration"]
        P["Post-game result service"]
        DB[("Convex database")]
        A --> L
        A --> G
        A --> C
        A --> R
        L <--> DB
        G <--> DB
        C <--> DB
        T <--> DB
        R <--> DB
        B <--> DB
        P <--> DB
        C --> T
        T --> G
        B --> G
        G --> P
    end
    E["Pure TypeScript game engine"]
    H["Heuristic bot"]
    N["Future neural inference worker"]
    UI <--> AUTH
    UI <-->|Reactive queries and mutations| A
    AUTH --> A
    G <--> E
    B <--> H
    B <-.-> N
```

### 2.1 Responsibility separation

| Layer                  | Responsibilities                                                                                                             | Must not do                                                                        |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| React                  | Layout, current authorized observations, transient selection UI, countdown display, sequential catch-up                      | Decide ownership, authorize actions, calculate winners, store live request history |
| Convex                 | Auth, persistence, room membership, transactions, logical clock, scheduler, controller leases, event delivery, orchestration | Reimplement game rules, trust client clocks, expose private state                  |
| Game engine            | Rules, transitions, action validation, deterministic randomness, scoring and observation projection                          | Database I/O, network requests, authentication, wall clocks                        |
| Heuristic/neural agent | Choose actions based on authorized seat observations                                                                         | Mutate state directly, read hidden cards, access unrestricted logs                 |
| Offline ML             | Simulation, training, calibration and evaluation                                                                             | Depend on production Convex for each simulated step                                |

No FastAPI backend, SQL database, ORM, custom WebSocket server, Redis queue or second authoritative service is required for the first version.

## 3. Authentication and accounts

### 3.1 Provider choice

Use Convex Auth v2, with Google OAuth and email/password. The official documentation describes it as a free, open-source auth solution running within the Convex application, with support for passwords and Google login. It is the first-party recommended option for new projects. Clerk has managed UI and user management, but introduces an external provider and potential paid upgrades. Literature does not currently require enterprise SSO or organization management.

Convex Auth removes a separate authentication-provider subscription, not all operational costs. Convex database/function usage and any email delivery service remain billable according to actual usage. The project uses `@convex-dev/auth` 2.1. Do not use v1 setup instructions.

Official references:

- [Convex Auth](https://docs.convex.dev/auth/convex-auth)
- [Convex authentication overview](https://docs.convex.dev/auth/overview)
- [Convex and Clerk](https://docs.convex.dev/auth/clerk)
- [Clerk pricing](https://clerk.com/pricing)

### 3.2 Account data model

Keep credentials, identity linkage, password hashes and authentication sessions in the auth component. Do not implement password hashing, OAuth or token issuance manually.

The auth component calls the internal mutation `users.createUser` for a new account. It inserts the `users` row, whose ID is the application's user ID. The row stores only display name, avatar, status, creation date and sign-in method. The display name comes from the Google profile (cut to 40 characters) and is otherwise `Player`. `users.updateProfile` can change the name and avatar, but no screen calls it yet. Do not use mutable display names or email addresses as authorization keys.

`requireUser` in `convex/lib/auth.ts` resolves the signed-in user for every protected function and rejects accounts whose status is not `active`.

Requirements:

- Require verified authentication for room creation, joining and gameplay.
- Resolve the actor server-side from the authenticated identity and seat mapping.
- Implement registration, sign-in, sign-out, email verification and secure password-reset flows using supported auth features.
- Link Google and password identities only through verified, supported account-linking flows. Never merge identities solely because an unverified email matches. Convex Auth v2 does not currently expose a linking API, so Google and password accounts stay separate.
- Use provider-supported session invalidation and protect account recovery endpoints with rate limits.
- Avoid exposing email addresses or authentication identifiers in room or game views.
- Configure Google OAuth redirect URLs separately for development and production.
- Send verification, recovery and security emails through Resend. Convex Auth v2 email/password currently supports only that provider.
- Keep room host status local to a room, not a global account role.

Public functions must authenticate and authorize each request. A valid identity alone is not sufficient for membership or action permission.

## 4. Rooms, seats and lobby lifecycle

### 4.1 Room state

Room codes are private, generated with trusted randomness, normalized before lookup, and checked for collisions through the `by_code` index in the same transaction (up to eight attempts). A code is eight characters from `ABCDEFGHJKLMNPQRSTUVWXYZ23456789`, which leaves out easily confused characters. The length is a technical default subject to abuse testing. Codes are not a substitute for authentication. Do not allow public room enumeration.

```mermaid
stateDiagram-v2
    [*] --> Lobby
    Lobby --> Lobby: Join / leave / configure / ready
    Lobby --> InGame: Host starts a valid six-seat game
    InGame --> Finished: Engine reaches five points
    InGame --> Cancelled: Second human detected offline
    Finished --> [*]
    Cancelled --> [*]
    Lobby --> Closed: Last human leaves
```

The diagram combines room and match states. A room is `lobby`, `in_game`, `finished` or `closed`. A match is `running`, `paused`, `finished` or `cancelled`, and cancelling a match closes its room. A cancelled match has no winner. Rematches need separate approval.

### 4.2 Lobby behavior

- Exactly six seat slots, indexed 0 to 5.
- Teams derive from alternating seat assignment. A room cannot start with an invalid roster.
- One account occupies at most one seat in a room.
- Permanent AI seats have a bot identity, configurable difficulty and no human account.
- Human members may mark themselves ready or unready.
- Any join, departure, removal, seat move, added bot or bot difficulty change clears the readiness of every human, so a match cannot start against a roster the players have not accepted. This is a technical default (section 18).
- Host may add/remove lobby bots, configure bot difficulty, move players between seats, and remove any member except themselves. Moving a member to an occupied seat swaps the two.
- New humans and bots take the first open seat.
- Host cannot alter seats, teams, scores, bot difficulty or original human ownership once a match begins.
- Start is transactional, requires host identity, exactly six occupied slots, two valid teams and all human players ready.
- Concurrent joins, seat moves and start attempts cannot overfill or initialize multiple matches. Starting a room that already has a match returns that match.
- The host role is not authority to see private hands or bypass rules.
- When the host leaves the lobby, the human who joined earliest becomes host. The room closes if no humans remain. This is a technical default (section 18).
- `rooms.leave` works only in the lobby. An in-progress host disconnect is treated like any other human disconnect; it does not end the match or transfer ownership of the seat.

## 5. Database architecture

Keep authoritative game state in one compact private game document. Six players and 54 cards are small enough for an atomic transition. Append events, accepted command records and catch-up records separately so the game document never grows with match duration.

`convex/schema.ts` is the executable schema, and `convex/lib/engineValidators.ts` holds the runtime validators for engine types. Use explicit discriminated variants rather than unbounded arbitrary objects. The table below summarizes the schema.

### 5.1 Tables and indexes

| Table             | Key fields                                                                                                                                                                                                                                      | Indexes                                                      |
| ----------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| `users`           | displayName, avatar, status, createdAt, signInMethod                                                                                                                                                                                            | none; looked up by ID                                        |
| `rooms`           | code, hostUserId, status, activeGameId, createdAt, updatedAt                                                                                                                                                                                    | by_code, by_host_status                                      |
| `roomMembers`     | roomId, userId (null for bots), seatIndex, kind, ready, botDifficulty, joinedAt                                                                                                                                                                 | by_room, by_room_seat, by_room_user, by_user                 |
| `games`           | roomId, engineState, rulesetId, rulesetVersion, clock, runState, timerGeneration, timerJobId, pauseGeneration, graceExpiresAt, graceJobId, eventSequence, initialRandomWords, engineCommit, createdAt, finishedAt                               | by_room, by_run_state                                        |
| `gameSeats`       | gameId, enginePlayerId, seatIndex, teamId, originalUserId (null for permanent bots), controllerKind, controllerEpoch, graceUsed, connectionState, activeConnectionEpoch, acknowledgedSequence, deliveryTail, catchupSessionEpoch, botDifficulty | by_game, by_game_seat, by_game_player, by_game_user, by_user |
| `presenceLeases`  | gameId, seatId, sessionEpoch, lastSeenAt, expiresAt, state                                                                                                                                                                                      | by_game_seat, by_expiry                                      |
| `gameActions`     | gameId, actorKey, actionId, payloadDigest, acceptedRevision, receivedAt, controllerKind, controllerEpoch, logicalTimeMs, randomWords, command                                                                                                   | by_game_actor_action, by_game_revision                       |
| `gameEvents`      | gameId, sequence, revision, eventType, privatePayload, logicalTimeMs, wallTimeMs, controllerKind, controllerEpoch, enginePlayerId                                                                                                               | by_game_sequence, by_game_revision                           |
| `seatEvents`      | gameId, seatId, deliverySequence, sourceEventSequence, authorizedPayload                                                                                                                                                                        | by_game_seat_sequence                                        |
| `botJobs`         | gameId, seatId, controllerEpoch, phaseId, revision, decisionKey, status, attempts, expiresAt                                                                                                                                                    | by_decision_key, by_game_status                              |
| `gameResults`     | gameId, winnerTeam, scoreA, scoreB, finishedAt, rulesetVersion, participants (seat, account, final controller, action counts, human evidence, controller segments)                                                                              | by_game, by_finished_at                                      |
| `userGameHistory` | userId, gameId, resultId, finishedAt, teamId, seatIndex                                                                                                                                                                                         | by_user_finished, by_user_game                               |

`games.engineCommit` is reserved; nothing writes it yet. Seat events are stored only for seats with a human account. A `playerRatings` table is planned for section 12.2 and does not exist.

These are application tables; authentication component tables are separate. Avoid duplicating auth credentials in `users`.

Convex indexes accelerate lookups. Application logic must enforce uniqueness transactionally for room codes, membership keys, seat numbers, authentication mappings, action keys and result IDs. An index declaration alone is not a uniqueness constraint.

Prefer pagination and indexed range queries. Never scan the complete match history to process one command. Profile document sizes and function resource limits against the current Convex deployment.

### 5.2 Stable identities

Separate:

- Account ID: persistent human identity.
- Room member ID: temporary lobby membership.
- Engine player ID: stable participant identity for the duration of a match. Seats 0 to 5 are `A1`, `B1`, `A2`, `B2`, `A3`, `B3`.
- Seat index: immutable roster position in the match.
- Controller: human or AI authorized to act for that seat.
- Controller epoch: increasing token invalidating work from previous controllers.

A substitute bot is not a new player. It never receives a new hand, switches team, or changes original account attribution.

### 5.3 Private and public state

`games.engineState` is the sole source of card ownership, game phase and scores. The engine derives hand counts and scores; do not maintain independent gameplay counters that can drift.

Application state extends the engine with connection, controller and clock metadata. Those fields do not alter card ownership or game results.

Store public and per-seat outputs through explicit field allowlists. A public query never returns a raw game document. At game termination, the engine's authorized final reveal may expose the remaining hands to match participants.

```mermaid
flowchart LR
    R["Private authoritative game state"] --> P["getPublicState"]
    R --> S["getPlayerObservation"]
    R --> E["Private event record"]
    P --> U["Authorized participant public view"]
    S --> V["Own hand and legal actions"]
    E --> X["Internal replay and evaluator"]
    E --> F["Per-seat event projection"]
    F --> C["Restricted missed-event catch-up"]
```

Private history and per-seat delivery records must not be directly queryable by clients.

## 6. Server function contracts

Use generated Convex API types and runtime argument validators.

| Function                  | Type             | Authorization and responsibility                                             |
| ------------------------- | ---------------- | ---------------------------------------------------------------------------- |
| `users.me`                | query            | Authenticated own profile                                                    |
| `users.updateProfile`     | mutation         | Own profile only; not used by the UI yet                                     |
| `users.createUser`        | internalMutation | Called by the auth component for a new account                               |
| `rooms.create`            | mutation         | Authenticated user creates a private lobby and takes seat 0                  |
| `rooms.joinByCode`        | mutation         | Authenticated, valid code and available slot                                 |
| `rooms.get`               | query            | Room member only; sanitized roster                                           |
| `rooms.leave`             | mutation         | Own lobby membership only                                                    |
| `rooms.setReady`          | mutation         | Own lobby readiness                                                          |
| `rooms.moveSeat`          | mutation         | Lobby host; move or swap seats                                               |
| `rooms.removeMember`      | mutation         | Lobby host; any seat but their own; no live-player eviction                  |
| `rooms.addBot`            | mutation         | Lobby host; first open seat, difficulty integer 0-100                        |
| `rooms.configureBot`      | mutation         | Lobby host; difficulty integer 0-100                                         |
| `rooms.startGame`         | mutation         | Lobby host; atomic initialization                                            |
| `games.getView`           | query            | Authorized match participant; own projected live view                        |
| `games.submitAction`      | mutation         | Current human controller of a seat                                           |
| `games.activeMine`        | query            | The caller's running or paused match, if any                                 |
| `presence.connect`        | mutation         | Original account; opens a new session and invalidates the previous one       |
| `presence.heartbeat`      | mutation         | Valid active connection epoch                                                |
| `presence.expireLease`    | internalMutation | Validate stale lease guards; detect disconnection                            |
| `presence.expireGrace`    | internalMutation | Resolve current wall-clock pause generation                                  |
| `catchup.getNext`         | query            | Own reconnect session, current unacknowledged entry only                     |
| `catchup.acknowledge`     | mutation         | Own reconnect session, exact expected sequence                               |
| `catchup.acknowledgeLive` | mutation         | Own live session; confirm delivery of events seen during normal play         |
| `catchup.complete`        | mutation         | Own seat, caught up to committed tail; transfer controller                   |
| `results.get`             | query            | Authorized participant; null until the match has a result                    |
| `results.listMine`        | query            | Own paginated match history; not used by the UI yet                          |
| `timers.expirePhase`      | internalMutation | Verify current timer generation, phase and logical deadline                  |
| `bots.plan`               | internalMutation | Create or deduplicate bot decision jobs                                      |
| `bots.commitAction`       | internalMutation | Recheck all guards, choose the heuristic action, use the common command path |

`convex/auth.ts` exports the authentication functions:

- Session: `signOut`, `refreshSession`, `isAuthenticated`.
- Google: `startSignInWithGoogle`, `completeSignInWithGoogle`.
- Email and password: `signUpWithEmailPassword`, `completeSignUpWithEmailPassword`, `signInWithEmailPassword`, `changePassword`, `startChangeEmail`, `completeChangeEmail`, `startPasswordRecovery`, `checkPasswordRecovery`, `completePasswordRecovery`.
- `emailDeliveryConfigured`: whether `RESEND_API_KEY` is set. The UI offers email sign-in only when it is.

Internal functions are not callable through the public client API. There are no cron jobs; all delayed work uses the scheduler. Neural inference (`bots.infer`) and ratings (`ratings.evaluate`, `ratings.commit`) are planned names, not existing functions.

### 6.1 Gameplay mutation input

```ts
type SubmitActionInput = {
  gameId: string
  actionId: string
  expectedPhaseId: number
  expectedRevision: number
  controllerEpoch: number
  sessionEpoch: number
  action: PlayerAction
}
```

Derive the actual actor from server-side account and controller membership. Never accept a client claim of acting as another seat or the system. Client-provided phase, revision and epoch values are optimistic concurrency guards, not authority. The engine defines the allowed discriminated action payloads.

### 6.2 Transactional action execution

```mermaid
sequenceDiagram
    participant P as Human or bot controller
    participant C as Convex mutation
    participant D as Database
    participant E as Game engine
    participant S as Scheduler
    P->>C: Action ID, phase, revision, controller epoch, payload
    C->>D: Read state, controller and idempotency key
    C->>C: Authenticate and authorize
    C->>C: Check duplicate, run state and logical time
    C->>E: State, trusted command, time and entropy
    alt Accepted
        E-->>C: New state and domain events
        C->>D: Commit state, receipt and event projections
        C->>S: Schedule next deadline and bot work
        C-->>P: Sanitized acceptance receipt
    else Rejected
        E-->>C: Error
        C-->>P: Sanitized error, no gameplay changes
    end
```

Transaction order:

1. Runtime input validation; authenticate identity and authorized seat.
2. Resolve known action receipt before rejecting an otherwise stale replay from the same authorized origin. Reject reuse of an action ID with a different payload; never replay another seat's receipt.
3. Check match lifecycle, controller epoch, pause state and phase. For ordinary actions, require the expected revision. `CAST_VOTE` and `VOLUNTEER` need only the expected phase, so independent ballots still count after another accepted ballot. A ballot from the wrong round fails the phase check.
4. Derive trusted logical time and randomness in a Convex-compatible way.
5. Call `applyAction` with engine-defined arguments. Do not manually mutate cards, score or engine phase.
6. On success, validate invariants and atomically commit state, accepted-action receipt, ordered events and authorized seat-event projections as applicable.
7. Schedule or replace the deadline using the same transaction where needed. Schedule eligible bot work and result finalization.
8. Return only `accepted`, or `rejected` with the engine's error code. The client gets the next observation from its `games.getView` subscription.

A rejected action must not change engine revision, timer, ownership or public events. Rate-limit/security telemetry may be recorded independently without altering gameplay. Host-level idempotency is separate from engine phase checks; no processed-action-ID set is required inside the pure engine.

Do not call external inference or other external APIs inside a mutation. Convex documents that mutations are transactional and deterministic; external side effects belong in actions. Scheduled work created within a mutation commits with its transaction. See [mutations](https://docs.convex.dev/functions/mutation-functions) and [scheduled functions](https://docs.convex.dev/scheduling/scheduled-functions).

### 6.3 Randomness

`convex/lib/random.ts` draws a fresh 256-word tape with `crypto.getRandomValues` inside the mutation, for the initial deal and for every command. The initial tape is stored on the game, and each accepted action stores its tape, logical time and command. Together they allow a deterministic replay of the match.

Never accept a random tape or shuffle order from a browser. Do not use an external network operation inside a mutation.

## 7. Game clock and scheduling

### 7.1 Why a separate clock

The engine already accepts trusted timestamps and stores absolute deadlines. Directly editing every engine deadline on disconnection would undermine deterministic replay and timer phase guards.

Use a logical gameplay clock that freezes during application pauses. External disconnect grace and heartbeat leases use wall time. Both clocks are server-controlled.

Representation (`convex/lib/clock.ts`):

```ts
type GameClock = {
  wallAnchorMs: number
  logicalAnchorMs: number
  running: boolean
}
```

```text
logicalNow(wallNow) =
  logicalAnchorMs + (running ? max(0, wallNow - wallAnchorMs) : 0)
```

Initialize both anchors using a trusted server timestamp. On pause, compute current logical time, set the anchors to that logical time and current wall time, then freeze. On resume, preserve the logical anchor, set a new wall anchor and mark running. The next callback uses the engine's original logical deadline and converts the remaining logical duration into a wall-clock schedule.

All engine calls use the same logical time domain. Do not send wall-clock time to an engine whose state was initialized in a different domain. Persist clock anchor updates and controller state atomically.

### 7.2 Deadline scheduling

- Get current logical deadline using `getCurrentDeadline`.
- Persist a host `timerGeneration` separate from engine phase ID.
- Increment generation on pause, resume, deadline replacement or finish.
- Schedule an internal mutation at the calculated wall time.
- Guard every callback with game ID, expected phase ID and timer generation.
- The scheduler callback must re-read state, verify not paused/finished and check that logical time has reached the deadline.
- If called early, reschedule remaining duration with a correct guard.
- If late, apply the engine's existing expiration semantics; no arbitrary action can be accepted after its logical deadline.
- Best-effort cancellation of obsolete jobs may reduce work but is not relied upon for correctness.
- Every playable phase has a deadline, including teammate selection and endgame initiation.
- Stop all gameplay timers when the engine finishes.

Convex scheduled mutations are durable and retry transient failures according to its scheduler contract; scheduled actions have different execution guarantees. Guard against obsolete jobs and duplicate logical scheduling independently. See [Scheduler API](https://docs.convex.dev/api/interfaces/server.Scheduler).

```mermaid
flowchart TD
    A["Accepted engine transition"] --> B{"Current logical deadline?"}
    B -->|No| C["Invalidate old timer generation"]
    B -->|Yes| D{"Game running?"}
    D -->|No| E["Retain logical deadline; do not schedule gameplay timeout"]
    D -->|Yes| F["Compute wall deadline from logical remaining time"]
    F --> G["Schedule guarded internal mutation"]
    G --> H{"Still current, running and due?"}
    H -->|No| I["Ignore obsolete callback or reschedule if early"]
    H -->|Yes| J["Submit trusted TIMER_EXPIRED to engine"]
    J --> A
```

### 7.3 Example

Question begins at logical time 100,000 ms and expires at 130,000 ms. After 12 seconds of gameplay, a player disconnects. logical time freezes at 112,000 ms, leaving 18 seconds. If the player reconnects after 20 wall-clock seconds, resume the same phase with 18 logical seconds remaining. If their 30-second grace expires, activate their AI controller and resume with the same 18 seconds. The pause grants no extra gameplay time.

If an expiration is already due when disconnection is detected, do not use the pause to revive an expired action window. The disconnect handler processes an already-due engine deadline before it freezes the next state. If that transition finishes the game, no pause is entered.

## 8. Presence, disconnection and AI substitution

### 8.1 Presence leases

Transport reconnect events alone do not prove a particular seat is online. Use authenticated presence leases with explicit connection epochs and server timestamps.

Current behavior (the times are technical defaults, not confirmed product constants):

- Active game clients send a heartbeat every 5 seconds (`src/hooks/useGamePresence.ts`).
- A lease expires 15 seconds after the last valid heartbeat (`convex/lib/presence.ts`).
- The confirmed 30-second grace starts when the server detects the disconnection, not at the client's unverifiable estimate of when the network was lost.
- The client stops sending heartbeats while its browser tab is hidden. A tab hidden for about 15 seconds therefore counts as a disconnect. Returning to the tab connects again.
- There is no separate disconnect call. Signing out or closing the tab is detected through lease expiry.
- Stale heartbeats and obsolete connection epochs cannot reassert control or mark a newer session offline.
- A heartbeat only renews the lease. The scheduled expiry check reschedules itself if the lease was renewed, so heartbeats do not add timers.
- A human seat has one controlling client session. `presence.connect` always takes over: a second device or tab that opens the match invalidates the earlier connection epoch without asking. Whether to ask first is open (section 18).
- The client tries to connect up to three times and shows the error after each failure.
- A client that stays open but offline for longer than the lease does not reconnect by itself (section 19).

### 8.2 Seat control state machine

```mermaid
stateDiagram-v2
    [*] --> Human
    Human --> Grace: First detected disconnect
    Grace --> Human: Reconnect before grace expires
    Grace --> Bot: Thirty wall-clock seconds expire
    Human --> Bot: Later disconnect after grace used
    Bot --> CatchUp: Original account reconnects
    CatchUp --> Bot: Reconnect fails or disconnects
    CatchUp --> Human: Catch-up complete and atomic handoff
    Human --> Finished: Match ends
    Grace --> Finished: Match ends
    Bot --> Finished: Match ends
    CatchUp --> Finished: Match ends
    Finished --> [*]
```

Permanent AI seats do not enter human presence recovery.

A first detected disconnection consumes that player's single grace allowance, even if they reconnect early. During grace, freeze the entire match: gameplay mutations, bot actions, voting and gameplay timers. Presence and wall-clock grace expiration still operate. If all waiting humans reconnect early, resume immediately. A player who has used their allowance is replaced immediately upon a later detection.

At grace expiry, assign AI controllers to still-absent seats; resume gameplay using the preserved logical clock. Substitutes are heuristic bots. Once neural inference is approved and deployed, substitute bot selection may be updated through an explicit policy.

### 8.3 Multiple disconnected players

Confirmed policy (2026-12-26):

- A single human disconnect still uses the one 30-second grace, then AI substitution if that player remains absent.
- When a second human is detected offline, cancel the match immediately.
- Cancellation applies during another player's grace window and after a substitute bot has already taken a seat.
- A cancelled match has no winner. Current scores are unused. Close the room and match. Do not write a normal finished-game result.
- Permanent AI seats do not count as disconnected humans.
- No repeated pause from stale detections, duplicate sessions or catch-up reconnect attempts.

### 8.4 Race prevention and controller epochs

Controller changes increment a server-owned `controllerEpoch`. Each AI decision or human action carries the epoch at which it was authorized. Any in-flight action from an old controller is rejected.

Pause/resume, catch-up state, controller assignment, event cursor and timer schedule changes are committed atomically. A bot must not act after reclaim, and a reconnecting user must not act before reclaim. Do not transfer the original player's hand to another seat.

## 9. Sequential reconnect catch-up

### 9.1 Scope and information boundary

Normally, the only visible request history is the current/latest request; earlier requests must remain unavailable. Catch-up is a narrowly scoped exception for the original account that missed legitimate observations during a disconnection.

Capture per-seat authorized event projections at the time of the event, not by handing out complete private engine events or rebuilding them from a final omniscient state. Store the sequence and permission scope. The event projector must follow the same visibility rules as the ordinary live table.

A reconnecting player may see:

- Missed public requests and their outcomes, in original order.
- Permitted public declaration results, awarded sets and turn/vote status.
- Their own seat's authorized hand changes and actions taken by its substitute.
- Other information that would have been visible to that seat at that moment.

They must not see:

- Events from before the disconnected interval, other than an event that was entitled to be shown but not acknowledged at the connection boundary.
- Opponents' or teammates' hidden hands.
- Unpublished declaration drafts, private ballots or candidate pools.
- AI hidden memory, deductions, model probabilities or private logs.
- Earlier missed events again on demand after acknowledgment.
- A full downloadable or searchable game history during gameplay.

Use a per-seat ordered delivery stream, including authorized event projection sequence. The last successfully acknowledged normal live event defines a trusted continuity cursor. A client may not choose an arbitrary earlier start point. Do not rely on React subscription snapshots alone to capture every intermediate event when several transitions commit quickly.

Reconnection replay is not a guarantee that all observations were literally seen by a human. Delivery acknowledgment establishes a technical boundary. A user can remember, screenshot or record legitimately visible information; the server cannot absolutely prevent this. Limit what the app itself exposes.

### 9.2 Catch-up workflow

```mermaid
sequenceDiagram
    participant U as Reconnecting human
    participant C as Convex
    participant B as Active substitute
    participant D as Private authorized seat stream
    U->>C: Authenticate and reconnect original seat
    C->>C: Create catch-up session and fixed starting cursor
    loop Until caught up
        U->>C: Get next unacknowledged missed event
        C->>D: Read exact next authorized entry
        C-->>U: One missed event
        B->>C: Continue valid gameplay actions
        C->>D: Append newly authorized events
        U->>C: Acknowledge displayed sequence
    end
    U->>C: Request completion and reclaim
    C->>C: Verify cursor at current tail, controller epoch and phase
    alt More events arrived
        C-->>U: Continue catch-up
    else Safe atomic handoff
        C->>C: Increment controller epoch and assign human
        C-->>U: Current authorized game view
    end
```

The catch-up API returns at most one event at a time. `catchup.getNext` answers `event`, `caught_up` or `finished`; `catchup.complete` answers `behind`, `finished` or `reclaimed`. The server manages the reconnect session, connection epoch and cursor. The next event becomes available only after the current event is acknowledged. Acknowledgment is monotonic and idempotent; stale, skipped and out-of-order acknowledgments are rejected.

The AI remains active while the human catches up. Newly committed eligible events append to that seat's stream. Catch-up ends when its cursor reaches the latest committed entitled event and the human requests reclaim. Check both inside the handoff transaction to avoid gaps.

A safe action boundary means no partially committed game transition. If the substitute is awaiting inference, invalidate its result using the controller epoch. If the seat is in declaration selection or assignment, handoff preserves the existing locked set, phase and remaining timer; do not transfer private unsubmitted drafts or reset the timer. The human can complete the legal phase from their current observation. Voting ballots already accepted remain accepted.

If bots act so quickly that the human never catches up, the substitute bot keeps playing. Do not silently skip missed events or pause the match again.

If a human disconnects during catch-up, preserve the last acknowledged cursor and leave the AI in control. A subsequent reconnect continues without a new grace period or replay of acknowledged entries. If a match finishes during catch-up, disable live reclaim and return the permitted final result.

## 10. AI integration

### 10.1 Agent boundary

Both permanent lobby bots and substitutes submit actions through the same authoritative gameplay path as humans. They identify an existing seat, not a new game participant.

`convex/lib/heuristic.ts` is the current controller. It works only from the seat's current observation and keeps no memory. It starts a declaration whenever that is legal, picks the first eligible set and the first offered owner for each card, and otherwise requests a card from a set it holds. It is a fixed-strength placeholder: the stored `botDifficulty` does not affect it. The stronger heuristics in `packages/simulator` are not connected to Convex.

A future neural worker would receive a request of this shape:

```ts
type BotDecisionRequest = {
  gameId: string
  playerId: string
  controllerEpoch: number
  expectedPhaseId: number
  expectedRevision: number
  difficulty: number
  observation: PlayerObservation
  legalActions: LegalActionsView
}
```

Response: one engine-compatible `PlayerAction` plus decision key, expected phase/revision and controller epoch.

Bots may use only authorized observations and legitimate independent memory. A substitute cannot read prior private backend history to obtain a stronger memory than the absent human. Confirmed baseline: the substitute keeps only information that seat was allowed to know, starting from the seat's current authorized observation at takeover and retaining subsequent legitimately delivered events. Do not give it the human's unobserved historical memory or hidden cards.

### 10.2 Scheduling bot work

- After each accepted transition and controller change, determine authorized bot decisions from engine observation and legal-action interface.
- Create a unique job keyed by game, seat, controller epoch, phase and decision revision.
- The heuristic runs inside the internal mutation `bots.commitAction`, on the seat's authorized observation.
- For future neural inference, dispatch an internal action or authenticated worker request outside the transaction. Do not wait for an external inference service inside a mutation.
- Persist only the minimal data needed for job idempotency and diagnostics.
- On response, recheck current phase, revision, controller epoch, authorized actor, pause state and logical deadline. Reject stale outputs; if still eligible, enqueue a fresh decision.
- A job lives 60 seconds and gets at most three attempts. After that the phase deadline decides.
- No bot work after finished.

The future neural worker exports only the actor-side interface, not the centralized critic's hidden truth. Keep model version, difficulty and memory configuration pinned for a match when those features are introduced.

### 10.3 Attribution

Every accepted action records its seat and the actual controller kind and epoch. The result stores controller segments and action counts per seat, and marks the human evidence as `complete`, `partial`, `insufficient` or `not_applicable`. A post-game human rating must not attribute substitute-bot decisions to that human. AI difficulty is not personal skill rating.

## 11. Real-time frontend contract

Use Convex reactive queries for room and game views. No additional WebSocket server is required. See [Convex React](https://docs.convex.dev/client/react/overview).

- Subscribe only to the current room/game, own profile and appropriate result.
- Render private hand and legal actions from the authorized viewer projection.
- Use local UI state for selected card, draft declaration, visual animations and interaction state; do not persist every draft edit.
- Display countdown from the server-authoritative logical deadline and clock anchors, interpolated locally. Avoid writing timer values to the database each second.
- Treat client countdown as display only. Server rejects late actions even if the browser timer appears positive.
- Show explicit pause, substitute AI, reconnect and catch-up states.
- Prevent submission while paused, catching up, not authorized or awaiting action resolution.
- A stale-action rejection refreshes/reconciles with the current authorized view.
- Ordinary users see only current/latest permitted event state.
- A bounded per-seat event-delivery mechanism must provide ordered observation acknowledgment across reactive updates without exposing an arbitrary history endpoint. Do not assume every intermediate revision is delivered as an independent React rendering.
- Match completion shows remaining hands only after the engine's terminal transition.

## 12. Results, history and data retention

A terminal engine state is immutable. In the terminal transition, write one result record with winner, final scores, participant mappings, controller attribution summary, timestamps and ruleset version. Create indexed per-user history entries. Result creation is idempotent and cannot award any additional sets.

### 12.1 Retention

The owner selected indefinite retention of completed matches and private event logs. Implement no routine time-based deletion of those records unless policy is changed. This does not authorize public replay, unrestricted support access or reuse of human data for ML training.

Before production, define:

- Account deletion and user data removal/anonymization behavior.
- Privacy notice and consent for any human gameplay used in training.
- Restricted internal audit access and retention of security diagnostics.
- Storage budgets and archival access.
- Backup/export process and restoration tests.
- Whether and how a user can access completed personal match history beyond basic results.

Keep indefinite raw event history in append-only rows with bounded reads. At larger scale, separate archival storage could reduce hot-database costs after review; do not introduce it prematurely. Protect private ownership traces, random tapes, internal errors and identity data from all public queries.

### 12.2 Future model-based ratings

After a completed match, schedule a versioned evaluator to reconstruct each decision's authorized information and compare legal alternatives. Ratings are 0-100 with category breakdowns. They must not use omniscient hindsight as the decision benchmark or grade bot-controlled actions as human choices.

Persist evaluator status (pending, complete, failed, insufficient evidence), version and result separately from official game scoring. Evaluation failure cannot roll back or block game completion. See AI.md draft for proposed model evaluation approach; implement only after approval.

## 13. Authorization and abuse prevention

| Risk                           | Guard                                                                      |
| ------------------------------ | -------------------------------------------------------------------------- |
| Unauthenticated endpoint calls | Verify identity for every protected public function                        |
| Unauthorized room access       | Require membership; room code is a join mechanism only                     |
| Seat impersonation             | Derive actor from authenticated account and current controller epoch       |
| Host cheating                  | Host permissions limited to lobby operations and never private state       |
| Hidden card leakage            | Allowlist projections, no raw state or event queries                       |
| Replay of accepted action      | Scoped action ID receipt and payload binding                               |
| Stale action or timer          | Phase, revision, timer generation and controller guards                    |
| Multiple devices               | Single controlling connection epoch                                        |
| Pause abuse                    | One grace allowance per human per match                                    |
| Catch-up abuse                 | Server-owned cursor, one event at a time, no restart to arbitrary revision |
| Room code brute force          | Rate limits, sufficiently random codes, no room listing                    |
| Malformed inputs               | Runtime validators and engine validation                                   |
| Bot service impersonation      | Internal authenticated transport, scoped jobs and secret isolation         |
| Cost amplification             | Bounded heartbeats, query ranges, jobs and rate limits                     |

Application errors carry a code and a safe message (`convex/lib/errors.ts`):

- Access: `UNAUTHENTICATED`, `FORBIDDEN`, `RATE_LIMITED`
- Rooms: `ROOM_NOT_FOUND`, `ROOM_FULL`, `ROOM_NOT_READY`, `ROOM_CLOSED`, `ALREADY_IN_ROOM`, `INVALID_SEAT`, `INVALID_DIFFICULTY`
- Match: `GAME_NOT_FOUND`, `GAME_PAUSED`, `GAME_CANCELLED`, `NOT_CONTROLLER`, `STALE_CONNECTION`, `STALE_PHASE`, `STALE_REVISION`, `STALE_CONTROLLER`, `ACTION_ID_CONFLICT`
- Catch-up: `CATCHUP_NOT_COMPLETE`, `CATCHUP_SEQUENCE`

`ALREADY_IN_ROOM` and `CATCHUP_NOT_COMPLETE` are defined but not raised. An action the engine rejects returns the engine's own code. Avoid exposing ownership, private fallback eligibility or detailed internal faults through error differences.

Security controls and privacy/deletion policy require product review before public release.

Convex Auth already rate-limits email/password sign-up, sign-in and recovery. Application mutations use these technical defaults (`convex/lib/rateLimits.ts`), keyed by signed-in user:

- Room creation: 80 per hour, burst 80
- Room-code joins: 30 per minute, burst 10
- Action submissions: 120 per minute, burst 30
- Connection takeovers: 30 per minute, burst 8
- Catch-up acknowledgments, live acknowledgments and completion: 180 per minute, burst 40

Heartbeats are not application-rate-limited; a connected client pings every 5 seconds.

## 14. Code layout

Files directly in `convex/` define the schema and the functions; each file name is the function's module name (`convex/rooms.ts` holds `rooms.*`). Shared logic is in `convex/lib/`.

| Path                                                                                 | Contents                                                                                   |
| ------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------ |
| `convex/schema.ts`                                                                   | Tables and indexes                                                                         |
| `convex/convex.config.ts`                                                            | Components (auth, Google, password, email, Resend, rate limiter) and environment variables |
| `convex/auth.ts`, `convex/auth.config.ts`                                            | Convex Auth setup and exported auth functions                                              |
| `convex/users.ts`, `rooms.ts`, `games.ts`, `presence.ts`, `catchup.ts`, `results.ts` | Public functions, plus the internal presence jobs                                          |
| `convex/timers.ts`, `convex/bots.ts`                                                 | Internal scheduled functions                                                               |
| `convex/lib/commands.ts`                                                             | The single path for seat actions and timer expiry; deadline scheduling, events and results |
| `convex/lib/presence.ts`, `catchup.ts`, `bots.ts`, `rooms.ts`                        | Logic behind the modules of the same name                                                  |
| `convex/lib/heuristic.ts`                                                            | Bot policy                                                                                 |
| `convex/lib/projection.ts`, `attribution.ts`                                         | Per-seat event projection; controller segments                                             |
| `convex/lib/clock.ts`, `random.ts`, `codes.ts`, `seats.ts`, `store.ts`               | Logical clock, random tape, room codes, seat mapping, stored engine state                  |
| `convex/lib/auth.ts`, `errors.ts`, `rateLimits.ts`, `engineValidators.ts`            | Authorization, error codes, rate limits, validators                                        |
| `convex/_generated/`                                                                 | Generated by the Convex CLI; do not edit                                                   |
| `tests/convex/`                                                                      | Backend tests                                                                              |

Convex imports the engine's host entry `@literature/game-engine`. React imports only `@literature/game-engine/client`, which has client-safe types and utilities. The frontend layout is in [ARCHITECTURE.md](ARCHITECTURE.md).

## 15. Backend testing strategy

Backend tests use Vitest with `convex-test` in the `edge-runtime` environment and fake timers. Run them with `npm run test:backend`. `npm run eval:convex` runs selected suites and writes a report ([evals/README.md](../evals/README.md)).

The suites in `tests/convex/` cover auth guards, email sign-in guards, rooms, gameplay idempotency and stale revisions, session ownership, presence, substitution, cancellation, catch-up, bot job recovery, stored-tape replay, privacy and result attribution. There are no browser end-to-end tests, load tests or dedicated race suites yet. The table below is the target coverage; not every scenario has a test.

| Category        | Critical scenarios                                                                                                                                                     |
| --------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Auth            | Anonymous access, invalid session, account linking, verified user profile, own vs other account                                                                        |
| Rooms           | Duplicate joins, full room, code collision, nonmember reads, host-only operations, duplicate seat, invalid readiness, concurrent start                                 |
| Engine adapter  | Same input yields equivalent engine transition; no duplicate rules implementation; trusted time and entropy                                                            |
| Transactions    | Two concurrent state-changing requests, stale revisions, independent same-round votes, atomic settlement, rollback on exception                                        |
| Idempotency     | Same action replay, changed payload with reused ID, different actor using same ID, duplicate finish, duplicate bot job                                                 |
| Timers          | Just before/equal/after deadline, obsolete callback, late scheduler, replaced generation, teammate-selection and endgame-idle expiration                               |
| Pause clock     | Freeze question, selection, assignment and voting independently; resume exact remaining duration; multiple pauses; no clock regression; already-due expiry             |
| Presence        | Heartbeat expiry, stale lease, early reconnect, 30-second grace exact boundary, exhausted grace, duplicate sessions, simultaneous disconnects                          |
| Bot takeover    | Preserve identity and hand; legal-only actions; stale inference response; timeout and failure recovery; permanent vs substitute bot distinction                        |
| Catch-up        | Correct missed interval, one event per acknowledgment, no rewind, no skip, new events during catch-up, disconnect mid-catch-up, finish during catch-up                 |
| Controller race | Human vs substitute action, reclaim with bot inference in flight, phase change during handoff, old client epoch                                                        |
| Privacy         | Other hands, private ballots, owner assignments, random tape and raw logs inaccessible; indistinguishable equivalent live observations; missed-event projection checks |
| Results         | Victory at five only; one record; correct final reveal; controller attribution; no rating effect on score                                                              |
| Cost and scale  | Indexed queries, bounded event reads, no per-second writes, six-client match, job deduplication, document size and sustained heartbeat load                            |
| E2E             | Google/password authentication flows in supported test environment, lobby join, ready/start, mixed human/bot match, connection drop and recovery, final results        |

### 15.1 Detailed acceptance examples

1. Player disconnects 12 seconds into a question: freeze with 18 seconds remaining; resume after 30 wall seconds with 18 logical seconds.
2. Player returns after 7 wall seconds: no bot takes control; current phase and deadline remain equivalent in logical time; grace remains consumed.
3. Same player disconnects again: no global pause, AI takes over atomically.
4. Two different humans are offline at the same time, during a grace pause or after a substitution: the match is cancelled immediately, with no winner and no result record.
5. A paused declaration selection resumes with exactly the original remaining selection duration, and expiry deducts only logical selection time from the suspended question timer.
6. Scheduled selection expiry from before a pause arrives after resume: stale timer generation causes no state change.
7. Bot begins inference, human catches up and reclaims before it returns: stale controller epoch rejects bot action.
8. A new event arrives while a catch-up completion mutation races: check tail in the same committing transaction; catch-up must continue if behind.
9. Attempt to request event sequence from before disconnect or another seat: reject without exposing event content.
10. Human declared a set, bot later declares another while substituting: result attribution distinguishes both controllers.
11. Concurrent game-start operations: only one authoritative game created.
12. A terminal action settles the fifth point: stop all phase scheduling; no further action or bot takeover can modify the result.

### 15.2 CI

The `CI` workflow runs `npm test`, which includes the backend tests, on every pull request and on pushes to `main`. It does not run `eval:convex`.

Still to add:

- Browser multi-client integration tests using isolated test environments.
- Extended scheduler, reconnect and randomized race suites in dedicated CI runs.
- Benchmarks and usage metrics; no arbitrary performance gate until a baseline is established.

Never run destructive tests against production databases or real user accounts.

## 16. Deployment, cost and operational design

There is no production deployment yet.

- Frontend: Vercel (planned; the repository has no Vercel configuration).
- Backend and authentication: Convex Cloud.
- Environment variables: the root [README.md](../README.md#environment-variables) lists them. `VITE_CONVEX_URL` is the only one the frontend reads. The Google and Resend values are set on the Convex deployment and declared in `convex/convex.config.ts`.
- Use separate development and production deployments and distinct OAuth configuration.
- Maintain `.env.example` with variable names and placeholders only. Never expose service secrets with `VITE_` prefixes.
- Commit source schema and generated artifacts according to established repository conventions; do not commit local auth secrets or raw private traces.
- Verify schema changes in development, including migration of active-match records. Do not deploy a ruleset-changing migration mid-match without version compatibility.
- Track function failures, stale callback counts, action rejection rates, scheduler lag, bot latency, presence churn, log storage growth and database usage.
- Keep logs structured with game ID, phase, action ID and error code; redact private hands, credentials and raw engine payloads from routine operational logs.
- Use reactive subscriptions instead of polling; no second-by-second timer mutations.
- Heartbeats generate usage. Benchmark and tune presence behavior rather than assume auth or backend hosting is cost-free.
- Indefinite history and per-seat delivery records grow storage. Monitor actual volume and budget; distinguish hot data from future archive options.

Do not add queues, caches, distributed locks or additional services until a measured bottleneck justifies them.

## 17. Implementation roadmap

| Step | Deliverable                         | Acceptance criterion                                          | Status                                 |
| ---- | ----------------------------------- | ------------------------------------------------------------- | -------------------------------------- |
| 1    | Import the implemented engine       | Pure engine tests pass; bundler resolves host entry           | Implemented                            |
| 2    | Auth integration and own profile    | Google/password flows; protected queries and mutations        | Implemented; no profile editing screen |
| 3    | Schema and lobby functions          | Private codes, six-seat roster, host controls and readiness   | Implemented                            |
| 4    | Authoritative game initialization   | One atomic game per start; correct roster and state           | Implemented                            |
| 5    | Gameplay mutations and views        | All confirmed engine phases work with authorized projections  | Implemented                            |
| 6    | Logical clock and scheduler         | Timers and stale guards correct without real-time unit waits  | Implemented; open issue in section 19  |
| 7    | Event logs and idempotency          | Atomic receipts and private ordered events                    | Implemented                            |
| 8    | Heuristic bot integration           | Same action path; complete legal AI games                     | Implemented                            |
| 9    | Presence and pause/resume           | One 30-second grace, exact timer preservation and substitute  | Implemented; open issue in section 19  |
| 10   | Catch-up and controller handoff     | Sequential missed-event delivery, no history leaks or races   | Implemented                            |
| 11   | Final results and history           | Immutable result and correct user/controller attribution      | Implemented; no history screen         |
| 12   | End-to-end tests and deployment     | Multi-client matches, reconnect security and cost checks      | Not started                            |
| 13   | Future neural inference and ratings | Approved AI design, artifact/runtime validation and evaluator | Future                                 |

Human multiplayer does not depend on the PyTorch training pipeline. The heuristic substitute is sufficient for the confirmed reconnect behavior.

## 18. Decisions still requiring review

The following are technical recommendations rather than additional user-approved product rules:

- Presence heartbeat interval (5 seconds), lease expiry (15 seconds), and treating a hidden browser tab as a disconnect.
- Multi-device takeover: the newest connection wins without a prompt.
- Lobby host transfer to the earliest-joined human, closing an empty lobby, and clearing all readiness on any roster change.
- Leaving during an active match: `rooms.leave` is refused, so leaving is handled as a disconnect with no forfeit.
- Production Resend domain, sender address and account-recovery operations. Development can use Resend's onboarding sender, which delivers only to the Resend account email.
- Bot fallback difficulty. The lobby falls back to 50; difficulty has no effect on the current bot.
- Persistence strategy for bot memories after a worker restart, once bots have memory.
- Untimed operational failures and forfeits other than the confirmed multi-disconnect cancellation.
- Account deletion, consent and private archival policies despite indefinite retention.

A2, the immediate split-vote round resolution, was approved on 2026-12-25 and is recorded in section 1.2 and in [GAME_ENGINE.md](GAME_ENGINE.md). RULES.md remains unchanged.

No new gameplay behavior should be silently inferred from these defaults. Resolve any conflict with RULES.md or GAME_ENGINE.md before changing the affected feature.

## 19. Hardening notes

Human gameplay submissions require the active `sessionEpoch`, a matching connected seat, and an unexpired presence lease. A second device that connects increments the connection epoch and invalidates the earlier session. Stale sessions cannot submit actions, renew the lease, acknowledge events, or reclaim a seat. Idempotent retries are accepted only from the still-authorized session.

Catch-up rows are produced by an authorized projector. Each visible row corresponds to a domain event the seat was allowed to observe. Request rows include requester, target, card, and outcome. Private ballots are not projected to other seats. Delivery sequence is per seat and independent of the private domain sequence. Acknowledgments advance only when the client confirms delivery. Commit and disconnect do not advance `acknowledgedSequence`.

Bot jobs use `pending`, `running`, `suspended`, `completed`, `stale`, and `terminal_failure`. The schema also allows `failed` and `retryable_failure`, which nothing sets. Pause suspends eligible jobs. Resume requeues a suspended job only when the controller epoch, phase, and revision are unchanged. Unexpected mutation failures are rethrown so Convex can roll back the transaction.

Finished and cancelled matches stop gameplay, timers, and bot scheduling. Catch-up is not required after termination, and a finished seat is not transferred back to a human merely to dismiss the overlay.

Neural inference must not run inside a Convex mutation.

New matches store the initial random tape and accepted command records for future replay. Matches created before those fields existed are legacy non-replayable records. Human gameplay records are not automatically training data.

One-active-match-per-account is not an approved product rule. Active-match discovery is available through `games.activeMine` for the signed-in user only.

Open issues, found by reading the code and not yet confirmed on a deployment:

- **Phase timer expiry.** `timers.expirePhase` calls `scheduleGameDeadline`, which cancels `timerJobId`. That is the job still running, so the expiry can be lost and the match can stop there.
- **Reconnecting.** After a rejected heartbeat, `useGamePresence` stops and does not call `presence.connect` again. The player must hide and show the tab, or reload.
- **Active match lookup.** `games.activeMine` checks only the user's first eight seats, oldest first. A user with more matches may not be offered the current one.

Push to the configured development deployment with `npx convex dev --once`. Cloud smoke tests must stay within three matches and 50,000 function calls, use dedicated test accounts, and must not delete unrelated development data.

## 20. Reference documentation

Vendor references. The installed package also ships its own guides in `node_modules/convex/docs/`, which match the installed version:

- [Convex Auth](https://docs.convex.dev/auth/convex-auth)
- [Authentication](https://docs.convex.dev/auth/overview)
- [Convex overview](https://docs.convex.dev/understanding/overview)
- [Mutation functions](https://docs.convex.dev/functions/mutation-functions)
- [Scheduled functions](https://docs.convex.dev/scheduling/scheduled-functions)
- [Scheduler contract](https://docs.convex.dev/api/interfaces/server.Scheduler)
- [React integration](https://docs.convex.dev/client/react/overview)

**Design principle:** Convex owns application orchestration and authoritative persistence. The game engine owns game rules. A human or AI merely controls an existing seat and proposes actions. The distinction remains intact during pauses, reconnection, bot substitution and future neural inference.
