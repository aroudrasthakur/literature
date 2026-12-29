# Literature - Game Engine Technical Specification

**Specification version:** 1.0  
**Ruleset:** [RULES.md](RULES.md) v1.2  
**Flow reference:** [GAME_FLOWS.md](GAME_FLOWS.md)  
**Implementation:** Pure TypeScript  
**Status:** Implemented engine contract for `@literature/game-engine`. This document does not change the approved gameplay rules.

**Approved decisions (2026-12-25):** The project owner approved five interpretations, recorded in the sections named below. A4 is now synchronized with RULES.md 7.3.

**Approved decisions (2026-12-26):** Teammate selection and endgame idle now have 30-second deadlines. Timeout recovery uses a random eligible teammate, announced as random, or automatic initiation of the lowest-numbered eligible unresolved set.

- **A1.** `currentPublicEvent` shows the outcome of a transition, not the turn start (Section 7).
- **A2.** A voting round ends as soon as all three ballots are in without a majority (Sections 8.9 and 8.10).
- **A3.** `latestRequest` stays visible until the next accepted request (Section 12.2).
- **A4.** Naming an empty-handed teammate as a declared owner is rejected (Sections 8.4 and 8.5).
- **A5.** A random fallback is announced as random, without the pool (Sections 7 and 9.2).

## 1. Purpose and Architecture

The game engine is the authoritative implementation of Literature's gameplay rules. It supports live multiplayer execution through Convex, and local headless simulation for testing, dataset generation and future reinforcement learning.

The engine accepts an initialized game state, one action, and explicit trusted execution inputs. It validates the action, calculates a deterministic state transition, and returns the new state and domain events. Rejected actions must not change the state.

```mermaid
flowchart TD
    A[Convex Game Operations] --> B[Game Engine]
    C[Headless Simulator] --> B
    D[Unit and Property Tests] --> B
    B --> E[Action Validation]
    E --> F[State Transition]
    F --> G[Invariant Checks]
    G --> H[New State and Private Domain Events]
    H --> I[Authorized Observation Projection]
    I --> J[Human Client or AI Agent]
```

### 1.1 Architectural constraints

- RULES.md is the source of truth for gameplay. GAME_FLOWS.md is the visual companion.
- No dependency on React, Convex, databases, HTTP, browser APIs, Python or model inference.
- No direct calls to Date.now(), setTimeout(), Math.random() or implicit system randomness.
- No I/O, notifications, scheduler operations or database writes inside the engine.
- All card rules, timers, turn changes, scoring, voting and endgame transitions exist in one implementation.
- Engine inputs and outputs must be serializable as plain JSON-compatible values.
- Use strict TypeScript, immutable transitions and exhaustive handling of discriminated unions.
- Never expose authoritative hidden game state to a human or deployed AI participant.
- Do not implement account management, lobby operations, disconnects, forfeits, abandonment or other deferred application policies here.

Do not add a second Python game engine for training. The Python training adapter must drive this TypeScript engine.

## 2. Ruleset Configuration and Card Catalog

The following constants are fixed for version 1 of this ruleset.

```ts
export const RULESET = {
  id: 'literature-6p-v1.1',
  version: '1.2',
  playerCount: 6,
  teamCount: 2,
  playersPerTeam: 3,
  cardCount: 54,
  cardsPerPlayer: 9,
  setCount: 9,
  cardsPerSet: 6,
  winningScore: 5,
  questionMs: 30_000,
  teammateSelectionMs: 30_000,
  endgameIdleMs: 30_000,
  setSelectionMs: 10_000,
  assignmentMs: 60_000,
  voteRoundMs: 60_000,
  maxVoteRounds: 3,
  majorityVotes: 2,
} as const
```

Rules are not configurable per room in this engine version. A future ruleset change must be versioned and tested independently.

### 2.1 Domain identifiers

```ts
export type PlayerId = string
export type TeamId = 'A' | 'B'
export type SeatIndex = 0 | 1 | 2 | 3 | 4 | 5
export type SetId = 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9
export type Suit = 'S' | 'C' | 'H' | 'D'
export type Rank =
  '2' | '3' | '4' | '5' | '6' | '7' | '8' | '9' | '10' | 'J' | 'Q' | 'K' | 'A'

export type CardId = `${Suit}:${Rank}` | 'JOKER:RED' | 'JOKER:BLACK'

export type GameId = string
export type ActionId = string
export type PhaseId = number
export type Millis = number

export type CardDefinition =
  | {
      readonly kind: 'standard'
      readonly id: `${Suit}:${Rank}`
      readonly suit: Suit
      readonly rank: Rank
      readonly setId: SetId
    }
  | {
      readonly kind: 'joker'
      readonly id: 'JOKER:RED' | 'JOKER:BLACK'
      readonly color: 'red' | 'black'
      readonly setId: 9
    }
```

Examples: S:2 is the two of spades, H:A is the ace of hearts, and JOKER:RED and JOKER:BLACK are different card IDs.

Card assets and display names are outside the engine. The card ID must not change when the frontend artwork changes.

### 2.2 Immutable catalog

| Set | Name              | Membership                                 |
| --- | ----------------- | ------------------------------------------ |
| 1   | Low Spades        | S:2 through S:7                            |
| 2   | Low Clubs         | C:2 through C:7                            |
| 3   | Low Hearts        | H:2 through H:7                            |
| 4   | Low Diamonds      | D:2 through D:7                            |
| 5   | High Spades       | S:9, S:10, S:J, S:Q, S:K, S:A              |
| 6   | High Clubs        | C:9, C:10, C:J, C:Q, C:K, C:A              |
| 7   | High Hearts       | H:9, H:10, H:J, H:Q, H:K, H:A              |
| 8   | High Diamonds     | D:9, D:10, D:J, D:Q, D:K, D:A              |
| 9   | Eights and Jokers | C:8, H:8, D:8, S:8, JOKER:RED, JOKER:BLACK |

Define one immutable catalog indexed by CardId and one derived index from SetId to its six card IDs.

- No duplicated card definitions in game state.
- No card-specific special cases for requests or declarations involving jokers or eights.
- No wildcard behavior.
- The canonical card order used for serialization, shuffling, legal action ordering and simulations is set ID ascending, then the membership order in the table above.

## 3. Authoritative State Representation

Use a single source of truth for ownership: **cards contained in each player's hand, plus complete sets recorded as awarded**.

Do not maintain a second mutable card-owner map, team score counter, player card-count counter, or a separately mutable active-player field. Derive them from authoritative state. Optional computed indexes may be created within a transition but are not independent persisted state.

### 3.1 Player and awarded-set types

```ts
export interface Seat {
  readonly playerId: PlayerId
  readonly teamId: TeamId
  readonly seatIndex: SeatIndex
}

export interface PlayerHand {
  readonly playerId: PlayerId
  readonly cards: readonly CardId[]
}

export type DeclarationOutcome = 'correct' | 'incorrect' | 'assignment_timeout'

export interface SetAward {
  readonly setId: SetId
  readonly winningTeamId: TeamId
  readonly declaringPlayerId: PlayerId
  readonly outcome: DeclarationOutcome
}

export interface PublicRequest {
  readonly requesterId: PlayerId
  readonly targetId: PlayerId
  readonly cardId: CardId
  readonly outcome: 'success' | 'failure'
}
```

The immutable six-seat roster determines team membership. It contains six unique player IDs and distinct seat indexes. Seat parity alternates between the two teams. Account IDs, user profiles and bot implementation names are not game mechanics.

Store hands as an array indexed by seat or an equivalent validated keyed structure. Preserve unique player IDs and canonical card order. For membership lookups, compare exact IDs; never use arbitrary client fields as unchecked dictionary keys.

For each resolved set, store one SetAward; its card membership is obtained from the immutable catalog. No awarded card remains in a hand.

Derived values:

- Team score = number of awards for that team.
- Player card count = length of their hand.
- Team card count = sum of the three teammates' hand lengths.
- Unresolved sets = catalog set IDs not present in awards.
- Current owner of unresolved card = player whose hand contains it.
- Active player = actor encoded in the current phase, when applicable.

### 3.2 Timers

```ts
export interface Deadline {
  readonly startsAtMs: Millis
  readonly expiresAtMs: Millis
}
```

Deadline values are absolute integer milliseconds in the time domain supplied by the host. No timer object created by JavaScript scheduling APIs belongs in state.

The current phase ID serves as the timer identity. At most one active gameplay deadline exists at a time. A fresh timer, new vote round or phase receives a fresh phase ID, including when the same player retains their question turn.

### 3.3 Voting data

```ts
export interface Ballot {
  readonly voterId: PlayerId
  readonly candidateId: PlayerId
}

export type VoteRound = 1 | 2 | 3

export interface VoteRoundState {
  readonly round: VoteRound
  readonly deadline: Deadline
  readonly ballots: readonly Ballot[]
}
```

The voting team is determined by the phase. Do not persist or publish the secret list of endgame eligible holders. Derive it internally from the hands.

### 3.4 Game phases

Implement a discriminated union rather than independent flags like isDeclaring, isVoting, and isEndgame.

```ts
export type GamePhase =
  | {
      readonly kind: 'question'
      readonly phaseId: PhaseId
      readonly activePlayerId: PlayerId
      readonly deadline: Deadline
    }
  | {
      readonly kind: 'set_selection'
      readonly phaseId: PhaseId
      readonly declarerId: PlayerId
      readonly savedQuestionRemainingMs: Millis
      readonly deadline: Deadline
    }
  | {
      readonly kind: 'assignment'
      readonly phaseId: PhaseId
      readonly mode: 'normal'
      readonly declarerId: PlayerId
      readonly setId: SetId
      readonly deadline: Deadline
    }
  | {
      readonly kind: 'assignment'
      readonly phaseId: PhaseId
      readonly mode: 'endgame'
      readonly remainingTeamId: TeamId
      readonly declarerId: PlayerId
      readonly setId: SetId
      readonly deadline: Deadline
    }
  | {
      readonly kind: 'teammate_selection'
      readonly phaseId: PhaseId
      readonly outgoingPlayerId: PlayerId
      readonly deadline: Deadline
    }
  | {
      readonly kind: 'turn_vote'
      readonly phaseId: PhaseId
      readonly timedOutPlayerId: PlayerId
      readonly votingTeamId: TeamId
      readonly vote: VoteRoundState
    }
  | {
      readonly kind: 'endgame_idle'
      readonly phaseId: PhaseId
      readonly remainingTeamId: TeamId
      readonly deadline: Deadline
    }
  | {
      readonly kind: 'endgame_vote'
      readonly phaseId: PhaseId
      readonly remainingTeamId: TeamId
      readonly setId: SetId
      readonly volunteers: readonly PlayerId[]
      readonly vote: VoteRoundState
    }
  | {
      readonly kind: 'finished'
      readonly phaseId: PhaseId
      readonly winningTeamId: TeamId
    }
```

Important state constraints:

- No set is locked in set_selection.
- The set ID on assignment or endgame_vote is the authoritative lock.
- No normal question deadline runs in selection, assignment, or voting phases.
- Teammate selection and endgame idle each have a 30-second deadline.
- Once the game is finished, no gameplay action or timeout may alter it.
- Initialization creates the first question state. A pre-start room or lobby is not part of GameState.
- Internal intermediate computation states are not exposed or persisted. Settlement, winner checks and next-phase routing occur in the same accepted transition.

### 3.5 Complete internal game state

```ts
export interface GameState {
  readonly gameId: GameId
  readonly rulesetId: typeof RULESET.id
  readonly revision: number
  readonly lastAcceptedAtMs: Millis
  readonly seats: readonly Seat[]
  readonly hands: readonly PlayerHand[]
  readonly awards: readonly SetAward[]
  readonly latestRequest: PublicRequest | null
  readonly currentPublicEvent: PublicEvent | null
  readonly phase: GamePhase
}
```

PublicEvent is specified in Section 7. It contains only information safe for all game participants.

- Each accepted action increases revision once, even if it emits multiple domain events.
- A new phase takes the revision of the transition that created it as its phase ID, starting at 0. Phases that continue keep their existing ID.
- Multiple votes or volunteer registrations within one round can change revision without changing phaseId or deadline.
- Do not keep a mutable array of all previous game events in GameState. An optional private event log is owned by the host.
- The engine may keep only the latest public request and current public status. The full state itself remains private.

## 4. Engine Public API

The host package entry `@literature/game-engine` exposes the following contracts.

```ts
export interface InitializeGameInput {
  readonly gameId: GameId
  readonly seats: readonly Seat[]
}

export interface TrustedContext {
  readonly nowMs: Millis
  readonly randomWords: readonly number[]
}

export type TransitionResult =
  | {
      readonly ok: true
      readonly state: GameState
      readonly events: readonly DomainEvent[]
      readonly randomWordsConsumed: number
    }
  | {
      readonly ok: false
      readonly error: EngineError
    }

export function initializeGame(
  input: InitializeGameInput,
  ctx: TrustedContext,
): TransitionResult

export function applyAction(
  previous: GameState,
  command: unknown,
  ctx: TrustedContext,
): TransitionResult

export function validateAction(
  state: GameState,
  command: unknown,
  nowMs: Millis,
): ValidationResult

export function getLegalActions(
  state: GameState,
  playerId: PlayerId,
  nowMs: Millis,
): LegalActionsView

export function getPublicState(state: GameState): PublicGameView

export function getPlayerObservation(
  state: GameState,
  playerId: PlayerId,
  nowMs: Millis,
): PlayerObservation

export function validateInvariants(
  state: GameState,
): readonly InvariantViolation[]

export function getCurrentDeadline(
  state: GameState,
): { phaseId: PhaseId; expiresAtMs: Millis } | null

export function isGameFinished(state: GameState): boolean
```

`command` is `unknown` because the engine decodes it at runtime (section 5.1). `getLegalActions` and `getPlayerObservation` throw for a player ID that is not in the game.

Supporting return types are specified in the following sections. The host export provides these functions. The client export `./client` provides observation types and catalog utilities. The frontend never receives `GameState`.

## 5. Commands and Action Payloads

A command contains an authenticated actor, an action payload and a phase guard.

```ts
export type Assignment = {
  readonly cardId: CardId
  readonly ownerId: PlayerId
}

export type PlayerAction =
  | {
      readonly type: 'REQUEST_CARD'
      readonly cardId: CardId
      readonly targetId: PlayerId
    }
  | { readonly type: 'START_DECLARATION' }
  | { readonly type: 'SELECT_SET'; readonly setId: SetId }
  | {
      readonly type: 'SUBMIT_DECLARATION'
      readonly assignments: readonly Assignment[]
    }
  | { readonly type: 'SELECT_TEAMMATE'; readonly teammateId: PlayerId }
  | { readonly type: 'INITIATE_ENDGAME_VOTE'; readonly setId: SetId }
  | { readonly type: 'VOLUNTEER' }
  | { readonly type: 'CAST_VOTE'; readonly candidateId: PlayerId }

export type SystemAction = { readonly type: 'TIMER_EXPIRED' }

export type Command =
  | {
      readonly actionId: ActionId
      readonly expectedPhaseId: PhaseId
      readonly actor: { readonly kind: 'player'; readonly playerId: PlayerId }
      readonly action: PlayerAction
    }
  | {
      readonly actionId: ActionId
      readonly expectedPhaseId: PhaseId
      readonly actor: { readonly kind: 'system' }
      readonly action: SystemAction
    }
```

Initialize game through initializeGame(), not as an in-game player action.

### 5.1 Authentication and runtime input validation

Actor identity must come from the authenticated host session or authorized simulator. Never trust a playerId, a system-actor label, a timestamp or a random value supplied by a browser. A bot also submits actions for its authorized seat.

TypeScript types do not validate arbitrary runtime input. `applyAction` and `validateAction` decode the command themselves (`actions.ts`): they check action tags, exact keys, card and set IDs, array sizes, and that identifiers are strings of 1 to 128 characters. A malformed command returns `INVALID_INPUT`. The Convex adapter also validates arguments before it calls the engine.

Only the system actor can submit TIMER_EXPIRED. The phase token identifies the exact deadline or round. A player cannot call a timeout operation or target an old phase to bypass a timer.

### 5.2 Action-phase permission matrix

| Action                | Required phase            | Authorized actor                  |
| --------------------- | ------------------------- | --------------------------------- |
| REQUEST_CARD          | question                  | Active player                     |
| START_DECLARATION     | question                  | Active player                     |
| SELECT_SET            | set_selection             | Declarer                          |
| SUBMIT_DECLARATION    | assignment                | Designated declarer               |
| SELECT_TEAMMATE       | teammate_selection        | Outgoing player                   |
| INITIATE_ENDGAME_VOTE | endgame_idle              | Eligible holder on remaining team |
| VOLUNTEER             | endgame_vote              | Eligible holder on remaining team |
| CAST_VOTE             | turn_vote or endgame_vote | Member of voting team             |
| TIMER_EXPIRED         | Any phase with a deadline | Trusted system actor              |

No PASS_TURN, CANCEL_DECLARATION, CHANGE_LOCKED_SET, FORCE_WIN, or direct transfer action exists.

## 6. Validation, Errors and Transition Contract

### 6.1 Validation order

For each incoming command:

1. Validate basic command shape and trusted context.
2. Reject if game finished.
3. Check expectedPhaseId equals the active phase's ID.
4. Check actor belongs to the immutable roster or has system authority.
5. Check allowed action/phase pairing.
6. Apply the authoritative time guard.
7. Validate the action-specific membership, ownership and structure conditions.
8. Execute the transition using a new state value.
9. Apply scoring, terminal and next-phase routing as required.
10. Validate all post-transition invariants.
11. Return accepted state and events, or a rejected result without mutating previous state.

For timed player actions, nowMs must be strictly less than expiresAtMs. An expiration event is valid only at or after expiresAtMs. Every playable phase has a deadline, including teammate selection and endgame idle. The finished phase has no deadline guard but still uses phase IDs and actor authorization.

nowMs must be a finite, nonnegative integer in the same clock domain as the game state and cannot precede lastAcceptedAtMs. Stale callbacks and out-of-order commands must not change state.

### 6.2 Error codes

```ts
export type EngineErrorCode =
  | 'INVALID_INITIALIZATION'
  | 'INVALID_INPUT'
  | 'INVALID_TIME'
  | 'GAME_FINISHED'
  | 'STALE_PHASE'
  | 'UNKNOWN_PLAYER'
  | 'UNAUTHORIZED_ACTOR'
  | 'INVALID_PHASE'
  | 'DEADLINE_EXPIRED'
  | 'DEADLINE_NOT_REACHED'
  | 'INVALID_CARD'
  | 'INVALID_SET'
  | 'INVALID_TARGET'
  | 'ILLEGAL_REQUEST'
  | 'DECLARATION_NOT_ELIGIBLE'
  | 'INVALID_ASSIGNMENT'
  | 'INVALID_CANDIDATE'
  | 'ALREADY_VOLUNTEERED'
  | 'ALREADY_VOTED'
  | 'RANDOMNESS_EXHAUSTED'
  | 'INVARIANT_VIOLATION'

export interface EngineError {
  readonly code: EngineErrorCode
}

export type ValidationResult =
  { readonly ok: true } | { readonly ok: false; readonly error: EngineError }

export interface InvariantViolation {
  readonly code: string
  readonly detail: string // trusted diagnostics only
}
```

Rejected actions do not reset any deadline, award points, change ownership, create public events, advance revision or consume caller-visible randomness. Do not embed hidden owners, complete hands, actual eligible fallback pools or private invariant details in client-facing errors.

A structurally valid but strategically incorrect declaration is accepted and resolved as incorrect, not rejected as an invalid action. A legal request for a card the target does not possess is accepted and fails naturally, not rejected.

Host-level idempotency uses actionId and authenticated actor/game identity. The pure engine does not need an indefinitely growing list of processed action IDs. The host must return the original accepted result or safely no-op a duplicate, without invoking the transition twice. Phase guards separately reject stale actions and timer callbacks.

## 7. Domain Events and Public Projection

Commands represent intent. Domain events represent authoritative facts after an accepted transition. Multiple events produced by a single command share its resulting revision and have deterministic ordinal positions.

Define a discriminated union of domain events with at least the following event types and payloads:

| Domain event                | Internal payload                                                  |
| --------------------------- | ----------------------------------------------------------------- |
| GAME_INITIALIZED            | Game ID, starting player, roster; private deal available in state |
| CARD_REQUEST_RESOLVED       | Requester, target, card, success/failure                          |
| TURN_STARTED                | Active player, deadline                                           |
| SET_SELECTION_STARTED       | Declarer, deadline                                                |
| SET_SELECTION_CANCELLED     | Declarer, elapsed time, remaining question time                   |
| SET_LOCKED                  | Set ID, normal/endgame mode                                       |
| ASSIGNMENT_STARTED          | Declarer, locked set, deadline                                    |
| DECLARATION_RESOLVED        | Declarer, set, outcome, winning team                              |
| SET_AWARDED                 | Set ID, winning team                                              |
| SCORE_UPDATED               | Derived team scores                                               |
| TEAMMATE_SELECTION_REQUIRED | Outgoing player                                                   |
| TEAMMATE_SELECTED           | Selected teammate; choice or random                               |
| QUESTION_TIMED_OUT          | Previous active player                                            |
| VOTE_ROUND_STARTED          | Purpose, voting team, round, deadline                             |
| VOLUNTEER_REGISTERED        | Player, locked set                                                |
| VOTE_CAST                   | Voter, selected candidate, round                                  |
| VOTE_ROUND_FAILED           | Round                                                             |
| VOTE_RESOLVED               | Selected player; majority or random fallback                      |
| ENDGAME_STARTED             | Remaining team                                                    |
| GAME_FINISHED               | Winner and final scores                                           |

Private traces may include authoritative information needed for secure debugging or replay, but those traces are not returned to participants.

PublicEvent is a separately defined, sanitized union for the latest permitted status: turn start, selection opened/cancelled, set locked, assignment started, declaration result, teammate selection required, teammate selected, voting status, vote result, endgame started, or game finished. Public request information is held in latestRequest. Do not include an event list, exact pre-declaration owners, hidden candidate pools, or unsubmitted assignments.

**A1.** When a transition emits several events, `currentPublicEvent` shows the outcome, not the turn start: the declaration result, vote result, selection cancellation, or endgame start. `phase` already shows whose turn it is. If a declaration also starts the endgame, the declaration result is published and `phase` shows the endgame. If the declaration ends the game, the published event is game finished and it carries the last declaration result.

**A5.** `VOTE_RESOLVED` and the public vote result name the chosen player and whether the choice was by majority or by random fallback. They never include the fallback pool, its size, or other holders.

A vote event may expose the aggregate tally and voluntary candidates, not private eligibility. Do not expose individual ballots of other voters as a permanent reference. Each voter may see their own ballot.

Do not return the raw transition result or its private events to clients. The host projects the authorized view instead.

## 8. Transition Specifications

### 8.1 Initialization

Preconditions: six distinct player IDs, six distinct seats, two teams of three and alternating seating. No game state may pre-exist for the same active match unless the application explicitly starts a rematch as a new game.

1. Build canonical deck from the immutable catalog.
2. Shuffle all 54 cards using the trusted randomness mechanism in Section 11.
3. Deal nine cards to each player in stable seat order. Define a consistent deal algorithm: distribute one card to each successive seat for nine rounds.
4. Canonically sort each completed hand for stable serialization.
5. Set awards to empty, derived scores to zero, latestRequest to null.
6. Select starting player uniformly from all six seats using the next random draw.
7. Enter question phase and start a 30-second deadline.
8. Emit GAME_INITIALIZED and TURN_STARTED.

### 8.2 REQUEST_CARD

Valid only if actor is active, requested card ID exists, set unresolved, requester owns another card from that set but not the requested card, target is a nonempty opponent, and question deadline has not expired.

Check actual target ownership only after structural/gameplay validation.

**Success:**

1. Remove exactly one requested card from target hand and add it to requester hand.
2. Replace latestRequest with successful request.
3. Emit CARD_REQUEST_RESOLVED.
4. Check if a team has no remaining cards; if so enter endgame_idle.
5. Otherwise retain requester and start a fresh 30-second question timer with a new phase ID.

**Failure:**

1. No ownership change.
2. Replace latestRequest with failed request.
3. Emit CARD_REQUEST_RESOLVED.
4. Transfer active turn to targeted opponent and start a fresh 30-second question timer.

Do not expose the actual owner on a failed request or use actual target ownership to decide whether the request is legal.

### 8.3 START_DECLARATION

Requires question phase, active actor, positive time remaining and at least one unresolved set represented in the actor's hand.

1. Save the current question remaining time using max(0, expiresAtMs - nowMs).
2. Enter set_selection with actor as declarer.
3. Start a separate 10-second timer.
4. Emit SET_SELECTION_STARTED.
5. Expose eligible set IDs only to that declarer.

No set is selected or locked by this action. Other players cannot request cards, declare or vote during the selection window.

### 8.4 SELECT_SET

Requires set_selection, designated declarer, valid unresolved SetId, one or more of the set's cards in the declarer's hand, and an unexpired selection timer.

1. Lock the selected set by entering assignment mode normal with that set ID.
2. Start a fresh 60-second assignment deadline.
3. Emit SET_LOCKED and ASSIGNMENT_STARTED.
4. Produce private assignment options: all self-owned cards are fixed to self; each other card may be assigned to a teammate who holds at least one card.

**A4.** An empty-handed teammate is not offered as an owner. If both teammates are empty-handed and the declarer lacks a card of the locked set, no legal submission exists; the set is awarded to the opponents when the 60-second assignment timer expires. Selecting such a set remains legal under RULES 7.1.

Do not persist interactive assignment drafts in the core engine. The UI or simulator may construct a complete submission locally; editing a draft never refreshes a deadline.

### 8.5 SUBMIT_DECLARATION

Requires assignment phase, authorized declarer, valid structure and submission before deadline.

Structural checks:

- Exactly six entries.
- Each card appears exactly once.
- The entry IDs equal the locked set's six card IDs.
- Every asserted owner is a member of the declarer's team.
- All cards actually held by the declarer in the set are assigned to the declarer.
- No other card is assigned to the declarer.
- **A4.** No card is assigned to a teammate whose hand is empty. Such a submission is rejected as `INVALID_ASSIGNMENT`.

Do not validate other players' private ownership while editing a draft. Only evaluate ownership after accepting a complete structurally legal submission.

For every card compare the asserted owner with the actual owner. All six must match for a correct declaration. Otherwise the outcome is incorrect, and the opposing team wins the set.

Call the shared set-settlement routine in Section 9. Assignment mode decides which normal/endgame routing follows.

### 8.6 SELECT_TEAMMATE

Requires teammate_selection, outgoing player as actor, and selected player on the same team with at least one card.

- Enter question with selected teammate active and a fresh 30-second deadline.
- Emit TEAMMATE_SELECTED with method choice, then TURN_STARTED.

The outgoing player has 30 seconds. If the deadline expires first, select a random eligible teammate, announce the choice as random, and start that teammate's question timer.

### 8.7 INITIATE_ENDGAME_VOTE

Requires endgame_idle, actor on remaining team, selected unresolved set and actor holding at least one of its cards.

1. Enter endgame_vote locking that set.
2. Initialize empty volunteers and ballots.
3. Start voting round 1 with a 60-second deadline.
4. Emit SET_LOCKED and VOTE_ROUND_STARTED.

The first committed valid initiation wins the lock. Later competing initiations fail because the phase is no longer endgame_idle. The initiator is not automatically nominated; volunteering is a separate explicit action.

The remaining team has 30 seconds to initiate. If the deadline expires first, lock the lowest-numbered unresolved set that at least one remaining-team player holds and start endgame vote round 1.

### 8.8 VOLUNTEER

Requires endgame_vote, actor on the remaining team, before current round deadline, and actual possession of at least one locked-set card.

- Add the actor to volunteers exactly once.
- Emit VOLUNTEER_REGISTERED.
- Preserve the voting round, ballots, phase ID and deadline.

Other holders are never listed automatically. Repeat volunteering is rejected or host-level idempotently handled, without state changes. Candidates may remain volunteered across rounds of voting for the same set; ballots do not.

### 8.9 CAST_VOTE

Requires turn_vote or endgame_vote, voter on the voting team, open round and no existing ballot by that voter.

- Turn vote candidates: voting-team members with nonempty hands.
- Endgame vote candidates: registered volunteers who hold at least one card in the locked set.
- Voters may choose themselves if eligible.
- All three teammates may vote, even if they hold no cards.

Record one ballot without resetting deadline. Emit VOTE_CAST. If a candidate has two valid votes, resolve the selection immediately in this same transition. Otherwise keep current phase ID and timer.

**A2.** If the third ballot is recorded and no candidate has two votes, the round fails in the same transition. Rounds 1 and 2 start the next round with a fresh 60-second deadline, cleared ballots and a new phase ID. Round 3 proceeds to random fallback. A round with one or two ballots and no majority still runs until its deadline. A2 can only change the outcome when three candidates each receive one vote, because any smaller field gives some candidate two votes. The third ballot may consume randomness; if the tape is too short, return `RANDOMNESS_EXHAUSTED`, record no ballot, and allow the same command to be retried.

### 8.10 TIMER_EXPIRED

Requires matching phase ID, trusted system actor, and nowMs at or after that phase's deadline.

| Phase              | Expiration behavior                                                                                                                                                                |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| question           | End current turn; begin opponent vote round 1; no score or transfers                                                                                                               |
| set_selection      | Cancel before lock, deduct elapsed selection time from saved question time, resume with positive remainder or enter opponent vote                                                  |
| assignment         | Settle locked set as assignment_timeout; award opposing team and remove six cards                                                                                                  |
| turn_vote          | If round 1 or 2, clear ballots and start next 60-second round; after round 3 select random eligible candidate. A2 also ends a round early when the third ballot leaves no majority |
| endgame_vote       | Same round behavior; after round 3 select random actual eligible holder of locked set, even without volunteers. A2 applies the same way                                            |
| teammate_selection | Select a random eligible teammate, announce the choice as random, and start that teammate's question timer                                                                         |
| endgame_idle       | Lock the lowest-numbered unresolved set held by the remaining team and start endgame vote round 1                                                                                  |
| finished           | Reject or ignore stale event; no changes                                                                                                                                           |

Late callbacks for replaced timers must not cause duplicate effects. Section 10 defines the exact time arithmetic.

## 9. Shared Transition Helpers and State Routing

Avoid duplicating outcome logic between normal and endgame declarations.

### 9.1 Set settlement

Input: current assignment phase and outcome (correct, incorrect, assignment_timeout).

1. Confirm locked set is unresolved.
2. Determine winning team: declarer's team for correct; opposing team otherwise.
3. Remove all six catalog cards from every hand; assert exactly six distinct cards were removed.
4. Append one award for this set.
5. Emit DECLARATION_RESOLVED, SET_AWARDED and SCORE_UPDATED.
6. If derived winning score is 5, enter finished and emit GAME_FINISHED immediately.
7. Otherwise, if mode was endgame, release lock by entering endgame_idle with remainingTeamId.
8. Otherwise, if either team now has zero cards, enter endgame_idle and emit ENDGAME_STARTED.
9. Otherwise, if normal declarer has no cards, enter teammate_selection and emit TEAMMATE_SELECTION_REQUIRED.
10. Otherwise retain declarer and start a fresh question turn.

Winner detection must take precedence over all subsequent timers, voting and teammate selection. No score can exceed five.

### 9.2 Vote selection

When majority is reached or random fallback is drawn:

- Reconfirm selected player is eligible.
- Emit VOTE_RESOLVED.
- For turn_vote: enter question with selected player and fresh 30 seconds.
- For endgame_vote: enter assignment with mode endgame, selected declarer, the unchanged locked set and fresh 60 seconds.
- Do not introduce the initial 10-second selection phase into endgame, because the set is already locked.

When a new vote round begins, clear previous ballots and create a new phase ID and deadline. Keep the endgame locked set and volunteers for the duration of its voting session. There is no additional volunteer timer beyond that round's voting deadline.

**A2.** A new round, or a round-3 fallback, also begins when the third ballot is recorded without a majority.

**A5.** The public result of a random selection states that it was random and names only the chosen player.

### 9.3 Progression priority

```mermaid
flowchart TD
    A[Accepted card transfer or set settlement] --> B{Score reaches five?}
    B -->|Yes| C[Finish game]
    B -->|No| D{Previously in endgame?}
    D -->|Yes| E[Release resolved set lock]
    E --> F[Await next endgame initiation]
    D -->|No| G{Either team has no cards?}
    G -->|Yes| H[Enter final declaration stage]
    G -->|No| I{Normal active player empty?}
    I -->|Yes| J[Wait for teammate selection]
    I -->|No| K[Fresh normal question timer]
```

## 10. Time and Deadline Semantics

### 10.1 Host-provided clock

Use absolute millisecond timestamps. All timing is a pure calculation from supplied nowMs and phase data.

- A fresh phase begins at nowMs.
- expiresAtMs = nowMs + durationMs.
- Remaining time = max(0, expiresAtMs - nowMs).
- Player actions at exactly the deadline are expired.
- System timeout events at exactly the deadline are valid.

A scheduler may deliver late. The engine treats a timeout as the expiry of the matched phase; it does not retrospectively allow late commands. A new timer begins at the authoritative acceptance time of the transition, providing the next player their full allocated time.

### 10.2 Selection cancellation arithmetic

If set selection starts with saved remaining question time R:

- Selection deadline = selection start + 10,000.
- If valid set selection is accepted before deadline, start the independent 60,000 assignment timer.
- If selection expires, elapsed selection time is the selection window from its start to its deadline, capped at 10,000 ms. Do not charge scheduler delivery delay.
- Remaining question time after cancellation = max(0, R - elapsed selection time).
- If remaining time is positive, create a fresh question phase for the same player with that shortened duration.
- If zero, enter turn_vote immediately.

Examples:

| Saved question time | Selection outcome                           | Result                          |
| ------------------- | ------------------------------------------- | ------------------------------- |
| 22,000 ms           | Expires after 10,000                        | Resume with 12,000 ms           |
| 10,000 ms           | Expires                                     | Immediate opponent vote         |
| 6,000 ms            | Expires                                     | Immediate opponent vote         |
| 6,000 ms            | Valid selection at 8,000 ms                 | Begin full 60-second assignment |
| Any                 | Invalid selection before deadline           | Same selection timer            |
| Any                 | Valid set selected, then assignment expires | Opponent awarded locked set     |

The fourth row follows the independent 10-second selection window in RULES.md: the question timer remains suspended while choosing; deduction is applied on cancellation. A valid selection can therefore commit during the 10 seconds even if fewer than 10 seconds remained on the question timer.

### 10.3 Scheduler integration contract

Convex schedules callbacks outside the engine from getCurrentDeadline(). The scheduled command must contain the phase ID it was created for.

- Replaced question timer: old callback rejected.
- Vote accepted within same round: phase ID and deadline unchanged.
- New vote round: old callback rejected.
- Finished game: all pending callbacks are harmless stale events.
- A rejected action never restarts a clock.

No real scheduler is needed for headless simulation: advance the simulation clock to the next deadline and submit TIMER_EXPIRED with the matching phase ID.

## 11. Deterministic Randomness

The only random gameplay operations are:

1. Shuffle the initial deck.
2. Choose the initial active player.
3. Select an eligible player after three unsuccessful voting rounds.
4. Select a random eligible teammate when teammate selection expires.

The engine receives a trusted, read-only tape of unsigned 32-bit random words from the host. This avoids an impure RNG callback or internal dependency on Node.js crypto. The same initial state, action sequence, clock sequence and random tapes must produce identical outcomes.

- Production adapter generates random words using an appropriate server-side cryptographically secure source.
- Offline seeded simulator generates a reproducible sequence.
- Use Fisher-Yates for the shuffle with unbiased bounded draws.
- Map a random word to an index by rejection sampling: reject words at or above the largest multiple of the bound less than or equal to 2^32; otherwise use the remainder.
- Choose fallback candidates in canonical seat order. In endgame, the fallback candidates are all actual eligible holders, not just volunteers.
- Validate random words and consume sequentially only when needed.
- Return randomWordsConsumed alongside accepted state; if tape is insufficient, return RANDOMNESS_EXHAUSTED without applying any partial transition. Host retries with sufficient trusted entropy and the same intended command.
- Nonrandom transitions consume zero words.
- The private replay record must retain the randomness actually used, never expose it through observations.

The entropy mechanism is a proposed implementation choice, not a new game rule. A different pure, reproducible and securely hosted RNG implementation may be used if its contract is documented.

## 12. Legal Actions and Information Visibility

### 12.1 Legal action representation

Expose a compact discriminated LegalActionsView instead of constructing a massive cross-product of declaration assignments.

```ts
export type LegalActionsView =
  | { readonly kind: 'none' }
  | {
      readonly kind: 'question'
      readonly requests: readonly {
        cardId: CardId
        targetId: PlayerId
      }[]
      readonly canStartDeclaration: boolean
    }
  | {
      readonly kind: 'set_selection'
      readonly eligibleSetIds: readonly SetId[]
    }
  | {
      readonly kind: 'assignment'
      readonly setId: SetId
      readonly fixedSelfCards: readonly CardId[]
      readonly choices: readonly {
        cardId: CardId
        ownerOptions: readonly PlayerId[]
      }[]
    }
  | {
      readonly kind: 'teammate_selection'
      readonly eligibleTeammateIds: readonly PlayerId[]
    }
  | {
      readonly kind: 'endgame_idle'
      readonly eligibleSetIds: readonly SetId[]
    }
  | {
      readonly kind: 'voting'
      readonly round: VoteRound
      readonly canVote: boolean
      readonly candidateIds: readonly PlayerId[]
      readonly ownBallot: PlayerId | null
      readonly canVolunteer: boolean
    }
```

Use legal kind none when the viewer cannot act, the game is finished or an applicable deadline has passed. The current code makes two exceptions: a voter who has already voted still gets `voting`, with `canVote: false`, and a player in endgame idle who holds no unresolved card gets `endgame_idle` with an empty set list. Callers must check those fields and not only the kind. For normal questions, request candidates come from catalog membership, the viewer's own hand and public opponent card counts only. Include requests that would fail against the actual target: they are valid actions.

Assignment options are generated from the declarer's own cards and teammate IDs, not true hidden owners. A complete incorrect allocation remains a legal submission. The observer must never receive a hint indicating which remaining assignment is correct.

**A4.** `ownerOptions` lists only teammates who hold at least one card. An empty-handed teammate is omitted.

For endgame voting, list volunteers only. canVolunteer is a private capability for the requesting viewer, not a public eligibility list. Do not expose unselected eligible fallback holders.

### 12.2 Public game view

```ts
export interface PublicPlayerView {
  readonly playerId: PlayerId
  readonly teamId: TeamId
  readonly seatIndex: SeatIndex
  readonly cardCount: number
}

export interface PublicGameView {
  readonly gameId: GameId
  readonly revision: number
  readonly phaseId: PhaseId
  readonly phase: PublicPhaseView
  readonly players: readonly PublicPlayerView[]
  readonly scores: Readonly<Record<TeamId, number>>
  readonly awardedSets: readonly {
    setId: SetId
    winningTeamId: TeamId
  }[]
  readonly latestRequest: PublicRequest | null
  readonly currentPublicEvent: PublicEvent | null
  readonly finalHands: readonly PlayerHandView[] | null
}

export interface PlayerObservation {
  readonly playerId: PlayerId
  readonly public: PublicGameView
  readonly ownHand: readonly CardId[]
  readonly legalActions: LegalActionsView
}
```

PublicPhaseView is an explicit sanitized union derived from GamePhase. Its allowed fields are described below. Do not implement it by spreading authoritative phase data.

| Phase              | Public fields beyond kind and phase ID                                                |
| ------------------ | ------------------------------------------------------------------------------------- |
| question           | Active player, absolute deadline                                                      |
| set_selection      | Declarer, selection deadline; no eligible-set list or saved private choice            |
| assignment         | Declarer, locked set, mode and assignment deadline                                    |
| teammate_selection | Outgoing player and selection deadline                                                |
| turn_vote          | Voting team, round, deadline, public eligible candidates and aggregate tally          |
| endgame_idle       | Remaining team and initiation deadline                                                |
| endgame_vote       | Remaining team, locked set, round, deadline, voluntary candidates and aggregate tally |
| finished           | Winning team                                                                          |

All current timers are public display data; the host may provide current authoritative time separately. finalHands must remain null until finished, then contain all remaining hands. Every participant also receives their own current hand separately.

**A3.** `latestRequest` remains visible until the next accepted request, including while a declaration or vote is in progress. A rejected request does not replace it.

### 12.3 Projection and no-history requirements

```mermaid
flowchart LR
    A[Private authoritative state] --> B[Explicit public projection]
    A --> C[Private actor capability projection]
    A --> D[Private log and training truth]
    B --> E[Authorized player observation]
    C --> E
    D -. Never during play .-> X[Blocked from clients and deployed policies]
```

- Do not send complete game state and rely on CSS or frontend logic to hide cards.
- Build public and per-player observations by field allowlist, not by deleting a few sensitive fields.
- latestRequest is replaced on the next accepted request; no live history endpoint or public event archive.
- Keep historical ownership, complete drafts and secret fallback eligibility out of public data.
- Secure internal replay/testing truth may contain full ownership, but the deployed actor policy must never receive it.
- AI uses the same getPlayerObservation() and legal actions as humans. It can maintain its own recurrent memory of legitimate observations.
- Do not add a server-provided card tracking aid or strategic deduction hint to human observations.

## 13. Convex Integration Contract

Convex remains the sole application backend and authoritative persistence layer. The engine package is imported by Convex operations; it does not open connections.

```mermaid
sequenceDiagram
    participant P as Human or AI Seat
    participant C as Convex Mutation
    participant E as Pure Engine
    participant D as Convex Game State
    participant S as Convex Scheduler
    P->>C: Action ID, expected phase ID, action payload
    C->>C: Authenticate session and derive actor
    C->>D: Read authoritative state and idempotency record
    C->>E: State, trusted command, timestamp and entropy
    E-->>C: Accepted state and domain events, or rejection
    alt Accepted
        C->>D: Commit state and private idempotency/event record
        C->>S: Schedule new current deadline when needed
        C-->>P: Accepted response; reactive authorized view
    else Rejected
        C-->>P: Sanitized error
    end
```

Architectural constraints for the adapter:

- Load state, evaluate command, commit updated state and associated accepted action record transactionally.
- Do not commit multiple game states for one action ID.
- Convex's concurrency boundary serializes competing actions for the same game. On a retry, reevaluate against the current authoritative state and phase guard, not a stale snapshot.
- Randomness and timestamps must come from a trusted, runtime-compatible adapter and stay stable for a retried logical command as needed. [CONVEX.md](CONVEX.md) sections 6.3 and 7 describe the adapter.
- Schedule deadline transitions using trusted system operations and phase IDs.
- Never serialize engine private state or events into public queries.
- Store state in the database using JSON-compatible representations. Exact table layout is specified in [CONVEX.md](CONVEX.md).
- All application authorization (authenticated accounts, membership, request limits and authenticated seat lookup) belongs at the Convex boundary and is defense-in-depth with engine actor checks. Confirmed account and room decisions are in [CONVEX.md](CONVEX.md).
- No additional FastAPI or Node HTTP server is required for game engine integration.

The simulator invokes initializeGame and applyAction directly rather than running Convex in every training loop.

## 14. Invariants

Validate these at initialization and after each accepted transition. Treat violations as internal faults, not ordinary gameplay errors.

### 14.1 Cards and scoring

- Catalog contains exactly 54 distinct card IDs and nine disjoint sets of six.
- Exactly six unique seats and hands exist.
- Each unresolved card occurs in exactly one hand.
- Each resolved card occurs in no hand and belongs to exactly one awarded set.
- Total hand card count + 6 times number of awards = 54.
- Each set is awarded at most once and only to a valid team.
- Derived team scores sum to number of awards.
- No score exceeds five.
- Only finished may contain a team with five points; finished has exactly one winner.

### 14.2 Phase and ownership

- question actor belongs to roster and holds at least one card.
- set_selection declarer holds at least one card; no set is locked.
- assignment declarer holds at least one card from the locked unresolved set.
- teammate_selection outgoing player has no cards; at least one eligible teammate exists, and both teams still hold cards.
- Turn-vote team is opposite timed-out player's team, with at least one eligible nonempty candidate.
- endgame phases occur only when one team has no cards and the other holds every unresolved card.
- endgame_vote has one locked unresolved set, and every volunteer holds at least one card from it.
- At most one assignment or vote is active; no overlapping timers.
- No playable phase contains a terminal winner.

### 14.3 Time, vote and logical state

- Deadline timestamps are valid monotonic integer milliseconds in the host time domain.
- At most one current deadline exists.
- Phase IDs never repeat within a game after leaving a phase.
- Accepted revisions strictly increase.
- All votes are from the appropriate team, one ballot per voter per round.
- Votes target candidates permitted for their purpose.
- Vote round is 1, 2 or 3.
- A majority is consumed by the same transition that records it.
- **A2.** Three recorded ballots without a majority cannot remain in an open round.
- Invalid or duplicate actions cannot modify state.
- A declaration resolution returns exactly one newly awarded set, even if multiple outcome events are emitted.
- Terminal state cannot be changed by stale actions.

Invariants should report detailed internal diagnostics, but these diagnostics must not be exposed to participants.

## 15. Simulation and ML Compatibility

The engine is the environment for AI training, not a neural network itself.

```mermaid
flowchart TD
    A[Python learning environment] <--> B[Persistent Node simulator]
    B --> C[Same TypeScript engine]
    C --> D[Authorized observations and action masks]
    D --> B
    C --> E[Private evaluation truth]
```

`packages/simulator` generates datasets by calling the engine directly ([DATA_GENERATOR.md](DATA_GENERATOR.md)). `ml/bridge/engine_server.ts` is a persistent Node process that gives Python JSON reset, step, observe and clock operations ([AI_IMPLEMENTATION.md](AI_IMPLEMENTATION.md)). Both follow these rules:

- Reset uses a supplied seed or deterministic random tape.
- Step applies one legal player command to the authoritative state.
- System transitions are driven by the simulation clock, not wall-clock waits.
- The simulator chooses appropriate actor IDs based on phase. Voting can involve multiple teammates; represent each ballot as a sequential accepted command without leaking private observations among agents.
- Preserve the normal request, selection, assignment, and voting rules in offline simulations.
- Return legal choices and authorized observations for the agent controlled by the training environment.
- Represent terminal state by isGameFinished and derived winner; no actions after terminal.
- Keep reward design, action factorization, model inputs, auxiliary targets, and training wrappers outside the engine.
- Evaluation-only truth or centralized training inputs must be kept separate from actor observations.
- Identical action, time and random tapes can replay the same match for debugging and regression tests.

For training, one may simulate deterministic time increments or timer expiration cases. Do not bypass the engine phase checks or implement a simplified incompatible ruleset without explicitly versioning it.

## 16. Package Structure

The implemented package is `@literature/game-engine`. Validation, requests, declarations, voting, lifecycle, and timers live in `transition.ts` rather than separate modules.

```text
packages/game-engine/
  package.json            exports "." (host) and "./client"
  tsconfig.json           also tsconfig.node.json
  vitest.config.ts        also vitest.stryker.config.ts, stryker.config.json
  src/
    index.ts  client.ts  types.ts  client-types.ts
    ruleset.ts  catalog.ts  initialize.ts  queries.ts
    actions.ts  transition.ts  copy.ts  time.ts
    randomness.ts  events.ts  observations.ts  invariants.ts
  sim/                    not exported
  tests/
  mutants/
  bench/
```

The host export `.` provides the nine functions in section 4, `GameState`, domain events, trusted context, ruleset constants, and catalog helpers. The client export `./client` provides observation types, ruleset constants, and catalog utilities, and does not expose `GameState` or transition functions. The catalog helpers `setIdOf`, `sortCardIds` and `compareCardIds` are exported only from `./client`. The package uses the repository's npm workspaces. No framework-specific imports are allowed in the engine.

## 17. Implementation Steps and Acceptance Tests

### 17.1 Milestones

| Step | Implementation                   | Completion criterion                                                       |
| ---- | -------------------------------- | -------------------------------------------------------------------------- |
| 1    | Domain types, ruleset, catalog   | 54 unique cards and correct nine sets                                      |
| 2    | Immutable state and selectors    | Single ownership source, derived scores and counts                         |
| 3    | Initialization and randomness    | Seeded shuffle, deals and starter are reproducible                         |
| 4    | Normal request transitions       | Success/failure/invalid behavior passes tests                              |
| 5    | Set selection and assignment     | Both timers, locking, success/failure and penalties work                   |
| 6    | Settlement and lifecycle         | Empty hands, endgame entry, five-point victory behave correctly            |
| 7    | Voting and timer dispatch        | Three-round logic, fallback, phase guards and expiry tests pass            |
| 8    | Endgame                          | Locking, volunteering, sequential declarations and empty-team victory pass |
| 9    | Observation and legal actions    | No private data leaks; humans and AI use same action rules                 |
| 10   | Simulation and invariant testing | Seeded complete matches and replay succeed                                 |
| 11   | Convex integration               | Implemented separately, after engine validation                            |

Milestones 1 through 10 are implemented in `@literature/game-engine`. Milestone 11 is implemented in `convex/`, as described in [CONVEX.md](CONVEX.md).

Use Vitest for engine unit and integration tests. Property-based tests cover random legal action sequences and conservation checks. Python is not required for the engine.

### 17.2 Required acceptance scenarios

| Test group                     | Cases that must pass                                                                                                                                                                                                                                                       |
| ------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Initialization                 | Duplicate seat or player rejected; invalid team sizes rejected; fixed canonical catalog; 6 hands of 9; unbiased-random selection mechanism; same tape gives same deal                                                                                                      |
| Requests                       | Success retains turn; failure transfers turn; one card transferred only; opponent's last card; ninth-set requests; held card, teammate, empty opponent and unrelated set rejected                                                                                          |
| Normal declaration eligibility | Out-of-turn, empty hand, unknown set, resolved set, and zero possession rejected; only actual eligible sets exposed privately                                                                                                                                              |
| Set selection                  | Selection starts 10 seconds; no premature lock; valid lock begins 60 seconds; invalid selection keeps deadline; cancellation 22s to 12s; cancellation 6s to timeout; selection accepted at 9,999 ms, rejected at 10,000 ms                                                 |
| Assignment                     | Six exact distinct cards; every declared owner teammate/self; self-owned mapping fixed; empty-handed teammate rejected; strategically wrong but structurally valid input resolves incorrect; malformed input rejected without hint; 60-second deadline; no switch/cancel   |
| Settlement                     | Correct set awarded to declaring team; incorrect/timeout to opponent; cards removed from all actual owners; one point per set; no duplicate award                                                                                                                          |
| Normal lifecycle               | Same declarer starts fresh 30 seconds when still nonempty; choose eligible teammate when outgoing empty; both-team/nonempty guard; team empty enters endgame                                                                                                               |
| Voting                         | 2 votes immediately resolve; one vote per voter; empty-handed voter allowed; invalid/noneligible candidate rejected; round resets ballots; three unresolved 60-second rounds; third ballot without a majority ends the round; random eligible fallback announced as random |
| Endgame                        | First initiation locks set; nonholder rejects; private volunteers; no volunteers can fall back to actual holder; sequential locks; no extra selection timer; 60-second assignment; empty team can win from incorrect declaration                                           |
| Terminal                       | All scores 5-0 through 5-4 and reversed; winner check before additional transfer or vote; unresolved cards remain in hands; no further actions; final reveal only when finished                                                                                            |
| Timing and concurrency         | Expired actions rejected at exact equality; obsolete timer callback ignored; same-phase vote does not reset timer; rejected input no reset; duplicate and racing commands handled atomically by host                                                                       |
| Privacy                        | Hidden-owner permutation consistent with own hand/public counts does not change legal request options; no private hand, seed, fallback pool, history or drafts in public view; different participant observes only own hand                                                |
| Determinism                    | Same state, commands, timestamps and random input reproduce same state/events; original state remains unchanged; invalid action consumes no random tape                                                                                                                    |
| Simulation                     | Complete six-agent seeded games; validate invariants after every accepted transition; replay recorded commands; force timeout and endgame branches; no legal action bypasses rules                                                                                         |

Use fixtures for specifically targeted branches rather than hoping a random simulator covers them. For automated full games, agents must choose legal actions or progress the simulation clock to a deadline; avoid a loop that repeatedly submits rejected actions without time advancement.

### 17.3 Definition of done

The game engine is complete when all of the following are true:

- All confirmed RULES.md v1.2 mechanics are implemented.
- Every gameplay phase has tested entry and exit transitions.
- Unit and scenario tests cover all rows in the rules acceptance table.
- Complete deterministic matches can be simulated without React, Convex, Python or network access.
- Typecheck and lint pass.
- Hidden-information projection tests verify both public and per-player output.
- No invariant violations occur during seeded simulations.
- No unapproved rules or fallback policies have been introduced.

## 18. Deferred Decisions and Technical Choices

### 18.1 Unresolved application policies

The game rules intentionally leave these unresolved:

- Player disconnect, reconnect, abandonment, forfeits and cancellation. Confirmed disconnect, pause, substitute and cancellation behavior is in [CONVEX.md](CONVEX.md); forfeits and abandonment remain unspecified.
- Permanent accounts and room/membership management. Confirmed product decisions for those application features are in [CONVEX.md](CONVEX.md); they are not engine rules.
- Long-term replay retention and post-game history availability. Confirmed history retention for completed games is in [CONVEX.md](CONVEX.md).

Simulation policies may still take eligible actions in teammate selection and endgame idle before those deadlines expire.

### 18.2 Proposed choices in this specification

These are implementation choices made to obtain a concrete contract, not extra gameplay rules:

- Stable string card IDs and canonical catalog/hand order.
- Hands plus set awards as the sole card-ownership representation.
- Derived scores and counts rather than duplicated counters.
- A discriminated phase union and monotonically increasing revision/phase IDs.
- Explicit clock plus trusted random tape with rejection sampling.
- One-card-per-seat dealing for nine rounds.
- Draft assignments remain local until complete submission.
- Volunteer registration persists during voting-round restarts for the locked set; ballots reset.
- Endgame initiation does not automatically volunteer its initiator.
- Public voting exposes aggregate tally rather than individual ballots; each voter may see their own.
- Selection-time deduction is capped to the actual 10-second selection window, not scheduler delivery delay.
- Time at exact expiry is excluded from the player action window as required by the rules.

If a proposed technical choice conflicts with RULES.md or an approved product decision, stop and resolve it before implementation.
