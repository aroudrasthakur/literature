---
name: Game Engine Package
overview: Implement the pure TypeScript Literature engine as an npm workspace package, verified by a layered adversarial test strategy traceable to RULES.md v1.1. Convex, UI, Python, and AI training stay out of scope.
todos:
  - id: record-decisions
    content: Record approved decisions A1-A5 in GAME_ENGINE.md and GAME_FLOWS.md before the affected code is written; leave RULES.md unchanged unless separately approved
    status: pending
  - id: workspace-setup
    content: Add npm workspaces, split host/client exports, Vitest projects, fast-check, purity lint rules, and root scripts
    status: pending
  - id: catalog-types
    content: Implement ruleset constants, domain types, and the 54-card catalog, with unit tests
    status: pending
  - id: state-invariants
    content: Implement GameState, phase union, selectors, and invariant checks, plus test builders that validate every fixture
    status: pending
  - id: init-randomness
    content: Implement the random tape, shuffle/deal, starter selection, and initializeGame, with tape boundary tests
    status: pending
  - id: requests
    content: Implement command decoding, the validation pipeline, and REQUEST_CARD, with malformed-input and request tests
    status: pending
  - id: declarations
    content: Implement set selection, assignment, cancellation arithmetic, and settlement, with timer boundary tests
    status: pending
  - id: lifecycle-voting
    content: Implement teammate selection, turn voting, timer dispatch, and winner-first routing, with ballot enumeration tests
    status: pending
  - id: endgame
    content: Implement endgame initiation, volunteering, declarer voting, fallback, and sequential declarations
    status: pending
  - id: observations
    content: Implement client-safe projections and legal actions, with isolation, leak-scan, and soundness/completeness tests
    status: pending
  - id: state-machine-tests
    content: Implement the 81-cell phase-action matrix, 29-edge transition coverage, contract tests, and ordered race tests
    status: pending
  - id: property-simulation
    content: Add fast-check properties, observation-only simulation policies, replay, truncation, and failure capture
    status: pending
  - id: benchmark-mutation
    content: Add informational benchmarks, the seeded-defect suite, and Stryker configuration
    status: pending
  - id: ci-docs-verify
    content: Add GitHub Actions workflows for the CI tiers, update architecture/roadmap/README, and run the full verification list
    status: pending
isProject: false
---

# Game Engine Implementation and Testing Plan

## 1. Scope and authority

Implement milestones 1-10 of [docs/GAME_ENGINE.md](docs/GAME_ENGINE.md) section 17.1.

Order of authority: [docs/RULES.md](docs/RULES.md) v1.1, then GAME_ENGINE.md, then [docs/GAME_FLOWS.md](docs/GAME_FLOWS.md). On conflict, stop and ask. RULES.md is not modified by this work.

**Out of scope**

- Convex integration, production authentication, persistence, transactional concurrency, and action-ID deduplication. These belong to the future Convex layer.
- React gameplay, rooms, Python, AI training, and an external simulator process.
- Recovery policies for untimed phases, disconnects, forfeits, or abandonment.

## 2. Approved decisions on ambiguous behavior

Approved by the project owner on 2026-12-25.

- **A1. `currentPublicEvent` shows the outcome, not the turn start.** When a transition emits several events, publish the declaration result, vote result, selection cancellation, or endgame start; `phase` already shows whose turn it is. If a declaration also starts endgame, the declaration result wins and `phase` shows endgame. If it ends the game, publish game finished carrying the last declaration result.
- **A2. A voting round ends as soon as all three ballots are in without a majority.** The third ballot is recorded and the round fails in the same transition: rounds 1 and 2 start the next round with a fresh 60 seconds, and round 3 goes to random fallback. With missing ballots the round still runs to its deadline. This fits RULES 12.1 ("a maximum of 60 seconds") and replaces GAME_ENGINE 8.9, which keeps the timer running.
- **A3. `latestRequest` stays visible until the next accepted request,** including during declarations and votes.
- **A4. Naming an empty-handed teammate as an owner is rejected** as `INVALID_ASSIGNMENT`, and that teammate is not offered as an option. This is stricter than RULES 7.3 and GAME_ENGINE 8.4-8.5.
- **A5. A random fallback is announced as random.** The public vote result names the chosen player and whether the choice was by majority or random. It never includes the pool, its size, or other holders.

**Consequences to note**

- A2 lets `CAST_VOTE` consume randomness in round 3. If the tape is too short, the ballot is not recorded and the command can be retried.
- A2 can only apply when there are three candidates, since any smaller field gives someone two votes.
- A4 leaves no legal submission if both teammates are empty-handed and the declarer lacks a card of the locked set. The set then goes to the opponents at the 60-second timeout. The winner is the same as before, because the opponents must hold the missing cards. Selecting such a set stays legal under RULES 7.1.

**Needs separate approval:** RULES.md 7.3 does not state the A4 restriction. Until its wording is amended, this plan and GAME_ENGINE.md record the decision.

**Deferred by RULES 18, not to be filled in:** no response during `teammate_selection`, and no initiation during `endgame_idle`. Tests assert that neither phase has a deadline or accepts a timeout.

## 3. Findings from the specification review

- **Three matching ballots can never all be recorded.** Two matching votes resolve immediately, so a third ballot is rejected as `STALE_PHASE`. The unanimous test asserts this.
- **`START_DECLARATION` is always eligible in a valid question phase.** The active player holds a card, and every held card is unresolved. The not-eligible branch is defensive and is tested only by direct unit call.
- **A game has no maximum length under the rules.** Players can keep requesting indefinitely. Truncation in request-heavy simulations is expected, not a defect.
- **Endgame always has a set left to declare.** Resolving all nine sets forces one team to at least five points first.
- **A repeated successful request is illegal; a repeated failed one can be legal.** After success the requester owns the card.
- **Initialization needs at least 54 random words:** 53 shuffle draws plus one starter draw, more if any are rejected.
- **Voting errors can leak.** Voting for a non-volunteer who holds the set and one who does not must return the same error.

## 4. Technical choices pinned by this plan

These settle details the specs leave open and do not change gameplay.

- Initial `revision` and `phaseId` are 0. A new phase takes the new revision as its ID.
- Either team may occupy seat 0, provided teams alternate. Seats may be supplied in any order and are stored by seat index.
- Shuffle runs from index 53 down to 1. A draw from a single candidate consumes no word.
- The whole supplied tape is validated as unsigned 32-bit integers. Unused valid words are allowed.
- `nowMs` may equal `lastAcceptedAtMs`. It must leave room for a 60-second deadline within the safe integer range.
- Unknown keys in a command are rejected as `INVALID_INPUT`.
- Voting-team members receive the `voting` legal-action view until the deadline, even after voting, so they can see their own ballot. `canVote` is false when there are no candidates.
- Projections return fresh copies that share no references with `GameState`.

**Failure classes**

- Malformed or illegal command: returned `EngineError`, no throw.
- Internal fault: returned `INVARIANT_VIOLATION`, previous state preserved.
- Programmer error, such as an observation for a player not in the roster: thrown error with no state details.

**Error mapping where the spec lists codes but not their use**

- Wrong player for the phase, player sending `TIMER_EXPIRED`, or system sending a player action: `UNAUTHORIZED_ACTOR`
- Timeout in an untimed phase: `INVALID_PHASE`
- Request target is self, teammate, or empty-handed: `INVALID_TARGET`
- Request for a held card or unrepresented set: `ILLEGAL_REQUEST`
- Request for a resolved set's card, or selecting a resolved set: `INVALID_SET`
- Selecting, initiating, or volunteering without holding a card in the set: `DECLARATION_NOT_ELIGIBLE`
- Any disallowed vote target: `INVALID_CANDIDATE`

## 5. Package and test layout

```text
packages/game-engine/
  package.json            exports "." (host) and "./client"
  tsconfig.json           lib ES2023 only, types []
  vitest.config.ts        projects: fast, extended
  stryker.config.json
  src/
    index.ts  client.ts  types.ts  client-types.ts
    ruleset.ts  catalog.ts  initialize.ts  queries.ts
    actions.ts  validation.ts  transition.ts  requests.ts
    declarations.ts  voting.ts  lifecycle.ts  timers.ts
    randomness.ts  events.ts  observations.ts  invariants.ts
  sim/                    not exported
    prng.ts  runner.ts  recording.ts  replay.ts
    policies/  random  request-heavy  declaration-heavy  timeout-heavy
  tests/
    unit/                 catalog, randomness, initialization, requests,
                          declarations, settlement, timers, voting, lifecycle
    integration/          normal-play, turn-vote, endgame, terminal, races
    state-machine/        matrix, edges
    contract/             immutability, revisions-phases, errors,
                          malformed-input, public-api, package-boundary
    security/             isolation-pairs, leak-scan, allowlist, error-parity
    properties/           invariants, rejections, legal-actions, replay
    simulation/           smoke, truncation, extended
    regression/           regression.test.ts, fixtures/*.json
    support/              builders, freeze, arbitraries, hidden-swap,
                          command-universe
  mutants/                defects.json, run.ts
  bench/                  throughput.ts, micro.ts, memory.ts
```

**Boundaries**

- Host entry: the nine functions in GAME_ENGINE section 4, `GameState`, domain events, and trusted context.
- Client entry: observation, public-view, legal-action, and public-event types, plus catalog and ID utilities. It never imports host modules.
- `tsconfig` omits DOM and Node types, so `setTimeout`, `fetch`, and `process` fail to compile. ESLint bans `Date`, `Math.random`, and React, Convex, or Node imports in `src/`.
- `sim/` uses only the host entry. Policies receive a `PlayerObservation` and never a `GameState`.

**Root changes**

- `workspaces: ["packages/*"]`, plus scripts `test`, `test:extended`, `test:stress`, `test:mutation`, and `bench`.
- Add the engine to the root TypeScript references.
- Ignore Stryker temp files, reports, and nested `dist` in Git, ESLint, and Prettier.

## 6. Implementation order

Each step lands with its tests. Later steps do not start while earlier tests fail.

1. **Types, ruleset, catalog.** Canonical order is set ID, then table order.
2. **State, selectors, invariants, builders.** Hands and awards are the only ownership record.
3. **Randomness and initialization.** Rejection sampling, Fisher-Yates, one card per seat for nine rounds.
4. **Command pipeline and requests.** Follow the GAME_ENGINE 6.1 validation order exactly. Check real ownership only after acceptance.
5. **Selection, assignment, settlement.** One settlement routine for correct, incorrect, and timed-out declarations.
6. **Lifecycle, turn voting, timers.** Check for a winner first, then endgame, then teammate selection, then a fresh turn.
7. **Endgame.** Lock on initiation; volunteers persist across rounds, ballots do not.
8. **Projections and legal actions.** Build by allowlist.
9. **Simulation, replay, properties.**
10. **Benchmarks, mutation testing, CI, documentation.**

## 7. Testing strategy

### Principles

- Expected results come from RULES.md and are written as literals, not computed with engine code.
- Every fixture passes `validateInvariants` before the action under test runs.
- Inputs are deep-frozen. All time comes from an explicit clock.
- Every rejection test checks that state is unchanged and no randomness was consumed.
- Coverage percentage is not an acceptance criterion.

### The twelve layers

1. **Unit:** one rule or helper at a time.
2. **Integration:** multi-step scenarios through `applyAction`.
3. **State machine:** the matrix and edges in section 8.
4. **Property-based:** generated legal and illegal sequences, with shrinking.
5. **Adversarial input:** malformed runtime values.
6. **Boundary:** each deadline at -1 ms, exact, +1 ms, and far past.
7. **Information isolation:** paired states with different hidden cards.
8. **Replay:** full games and mid-game checkpoints.
9. **Randomized simulation:** seeded games by strategy.
10. **Regression:** every past failure as a fixture.
11. **Benchmarks:** informational.
12. **Mutation:** seeded defects plus Stryker.

### Catalog and initialization

- Compare the catalog with a hand-written list of 54 IDs in nine sets. Check distinct jokers and set 9 membership, and that mutation attempts fail.
- Reject 5 or 7 players, duplicate players or seats, 4-2 teams, non-alternating seats, and unknown team IDs.
- Every deal gives six hands of nine with no duplicates. Inputs are unchanged.
- Tapes: 53 words fails as exhausted and 54 non-rejected words succeeds. Reject -1, 2^32, fractions, NaN, and strings.
- For bound 6, words 4294967292 through 4294967295 are redrawn and 4294967291 is accepted. A tape ending on a rejected word is exhausted.
- Crafted tapes select each of the six starters. A golden tape pins one exact deal.

### Requests

- One test per eligibility condition with all others satisfied, then pairwise combinations to pin error precedence.
- Cover each eight and joker as both the held and requested card.
- Success moves exactly one card and leaves the other four hands identical. Failure moves none, and names no owner in state, events, or views.
- Taking a target's last card continues play if their team still has cards, otherwise starts endgame.
- The same request on a hit state and a miss state gives the same `validateAction` result.

### Declarations

- For a declarer holding 1 to 6 cards of the set, enumerate every legal mapping: at most 32 with two teammates holding cards, one with a single such teammate. Exactly one is correct when the team owns all six, and none is correct otherwise.
- Reject naming an empty-handed teammate. With both teammates empty and a card missing, every submission is rejected and the timeout awards the opponents.
- Vary opponent-owned cards from one to all unknown cards.
- Holding no card is rejected at `SELECT_SET`; such a player never reaches assignment.
- Reject missing, extra, duplicate, and wrong-set cards, opposing owners, a self-owned card given to a teammate, and an unowned card claimed by self. No rejection hints at correctness.
- Attempts to change or cancel a locked set are rejected and keep the deadline.
- Each resolution removes six cards from their real owners, adds one award, and leaves all other cards untouched. Repeating the submission is rejected.

### Timers

- Run the four boundary offsets for question, selection, assignment, and each voting round, in both normal play and endgame.
- Cancellation with saved time R:
  - 22,000 ms resumes with 12,000
  - 10,001 ms resumes with 1
  - 10,000, 9,999, 6,000, and 1 ms go straight to the opponent vote
- A callback delayed by an hour deducts only 10,000 ms. The resumed timer starts when the callback is accepted.
- Repeated cancellations never increase the remaining time.
- Selection succeeds at 9,999 ms even when R was 1 ms, and is rejected at 10,000 ms.

### Voting

- Enumerate each voter choosing any candidate or abstaining, in every arrival order. Check the winner, the resolving ballot, and later ballots.
- Cover self-votes, empty-handed voters, second and changed ballots, opponents, ineligible candidates, and old rounds.
- A 1-1-1 split ends the round on the third ballot: new phase ID, ballots cleared, fresh 60 seconds. In round three it goes straight to fallback. The old round's timeout is then stale.
- One or two ballots without a majority wait for the deadline.
- A round-three split with an empty tape returns `RANDOMNESS_EXHAUSTED` and records no ballot; a retry with a valid word succeeds.
- A single eligible candidate still goes through a vote.
- Fallback after round three reaches every eligible candidate using crafted tapes, and is published as random. Majority results are published as majority.

### Endgame

- Entry by request, correct declaration, incorrect declaration, and assignment timeout, with either team left holding cards.
- Zero, one, and several volunteers. Volunteers persist across rounds while ballots clear.
- Fallback can choose a holder who never volunteered, and never a non-holder.
- Assignment starts with 60 seconds and no selection phase.
- Sequential sets, wins by both the remaining and the empty team, and requests rejected throughout.

### Hidden information

- **Swap generator:** exchange cards between two players other than the observer, keeping hand sizes. Keep only pairs that pass invariants, with identical public history and phase.
- For each pair, compare the public view, observation, and legal actions as serialized JSON. Run it for every phase and for observers on both teams.
- **Error parity:** submit the observer's full command set to both states and compare `validateAction` results.
- **Leak scan:** recursively walk views, errors, and serialized output for hidden card IDs, tape words, saved question time, eligible holders, and other players' ballots.
- **Allowlist:** compare exact key sets per phase, so a new field fails until reviewed.
- Mutate every returned view and confirm the state is unaffected.
- Earlier requests and declaration assignments never appear. Remaining hands appear only when finished.
- A fallback result exposes only the chosen player and the word random, whatever the pool size.
- `currentPublicEvent` follows the A1 order for every transition that emits more than one event.
- A tally combined with one's own ballot may imply another vote. This follows from the approved public tally and is not treated as a leak.

### Legal actions

- **Soundness:** every advertised action passes `validateAction` at the same time.
- **Completeness:** try all 54 x 6 requests, all nine sets, every candidate, and all 46,656 owner mappings for selected assignment fixtures. The accepted set must equal the advertised set.
- Hand-written expected lists guard against a bug shared by the generator and validator.

### Malformed input

- Null, undefined, arrays, missing or extra fields, unknown tags, wrong types, NaN, Infinity, negative or fractional times and phase IDs, oversized arrays, and nested objects.
- `__proto__`, `constructor`, and `toString` as player, card, and candidate IDs.
- fast-check `anything()` as the command: always a returned error, never a throw or state change.

### Determinism, immutability, and races

- Run each recorded game twice and compare state, events, errors, phase IDs, revisions, and words consumed after every step.
- Resume from every tenth checkpoint after a JSON round trip and reach the same end.
- Ordered races, each run in both orders:
  - two endgame initiations
  - submission against its timeout
  - request against question timeout
  - majority ballot against another ballot
  - late callback after a phase change
  - command after the game ends
  - repeated declaration

These prove the phase guards work. They do not claim transactional safety.

## 8. State-action compatibility matrix

Nine phases (normal and endgame assignment counted separately) by nine actions gives 81 cells: 16 allowed and 65 rejected. Rejected cells return `GAME_FINISHED` in `finished` and `INVALID_PHASE` elsewhere, using a current phase ID and a roster player (or the system for `TIMER_EXPIRED`). Nothing changes on rejection.

Every allowed player action also requires time before the deadline, where one exists. Every timeout requires the system actor at or after the deadline.

**question**

- `REQUEST_CARD`, active player, eligible card and target. Hit: one card moves, same player, fresh 30 s, or `endgame_idle` if a team is empty. Miss: target's turn, fresh 30 s. Errors: `INVALID_CARD`, `INVALID_SET`, `INVALID_TARGET`, `ILLEGAL_REQUEST`.
- `START_DECLARATION`, active player. To `set_selection`, saves remaining time, 10 s. Error: `DECLARATION_NOT_ELIGIBLE` (defensive).
- `TIMER_EXPIRED`. To `turn_vote` round 1, 60 s, no card or score change.

**set_selection**

- `SELECT_SET`, declarer holding a card of an unresolved set. To normal `assignment`, set locked, 60 s. Errors: `INVALID_SET`, `DECLARATION_NOT_ELIGIBLE`.
- `TIMER_EXPIRED`. To `question` with R - 10 s if positive, otherwise `turn_vote` round 1.

**assignment, normal**

- `SUBMIT_DECLARATION`, declarer, six well-formed entries. Set settled, then `finished`, `endgame_idle`, `teammate_selection` (all untimed), or `question` with 30 s. Error: `INVALID_ASSIGNMENT`.
- `TIMER_EXPIRED`. Opponents win the set, then the same routing.

**assignment, endgame**

- `SUBMIT_DECLARATION`, selected declarer. Set settled, then `finished` or `endgame_idle`. Error: `INVALID_ASSIGNMENT`.
- `TIMER_EXPIRED`. Empty team wins the set, then the same routing.

**teammate_selection**

- `SELECT_TEAMMATE`, outgoing player, teammate with cards. To `question`, 30 s. Error: `INVALID_TARGET`.

**turn_vote**

- `CAST_VOTE`, voting-team member without a ballot, candidate with cards. Same phase and deadline, or `question` with 30 s on majority. A third ballot without a majority starts the next round, or after round 3 uses random fallback. Errors: `INVALID_CANDIDATE`, `ALREADY_VOTED`, `RANDOMNESS_EXHAUSTED`.
- `TIMER_EXPIRED`. Next round with ballots cleared and 60 s, or after round 3 a random eligible player to `question` with 30 s.

**endgame_idle**

- `INITIATE_ENDGAME_VOTE`, remaining-team holder of the set. To `endgame_vote` round 1, set locked, 60 s. Errors: `INVALID_SET`, `DECLARATION_NOT_ELIGIBLE`.

**endgame_vote**

- `VOLUNTEER`, remaining-team holder. Same phase and deadline. Errors: `DECLARATION_NOT_ELIGIBLE`, `ALREADY_VOLUNTEERED`.
- `CAST_VOTE`, remaining-team member, for a volunteer. Same phase and deadline, or endgame `assignment` with 60 s on majority. A third ballot without a majority starts the next round, or after round 3 uses random fallback among actual holders. Errors: `INVALID_CANDIDATE`, `ALREADY_VOTED`, `RANDOMNESS_EXHAUSTED`.
- `TIMER_EXPIRED`. Next round with volunteers kept, or after round 3 a random actual holder to endgame `assignment` with 60 s.

**finished:** nothing is allowed.

**Transition edges (29), each with a named test**

- `question`: hit, miss, endgame, selection, timeout vote
- `set_selection`: lock, resume, timeout vote
- normal `assignment`: finished, endgame, teammate selection, question
- endgame `assignment`: finished, idle
- `teammate_selection`: question
- `turn_vote`: ballot, majority, next round by deadline, next round by split, fallback by deadline, fallback by split
- `endgame_idle`: vote
- `endgame_vote`: volunteer, ballot, majority, next round by deadline, next round by split, fallback by deadline, fallback by split

Every new phase or round gets a new phase ID. Ballots and volunteering that stay in the round keep it.

## 9. Properties and simulation

**After every accepted transition**

- 54 cards conserved; each unresolved card has one owner; no resolved card is in a hand.
- Roster and teams are unchanged. No set is awarded twice. Scores equal awards and never exceed five.
- Five points if and only if finished, with exactly one winner.
- At most one deadline, belonging to the current phase. Ballots and volunteers are eligible.
- Revision rises by one. Replaced phase IDs never return. This is checked across the trace, since one state cannot show it.
- A declaration resolution adds exactly one award.

Illegal commands are interleaved and must leave the state deeply equal. fast-check shrinks failures to a short command list.

**Simulation runner**

- Separate seeded streams for the engine tape and policy choices.
- Untimed phases progress only through an eligible player's action.
- `maxTransitions` is configurable; its default is set from measured game lengths.
- The result is either `completed` with the engine's winner or `truncated` with no winner, draw, or outcome.
- Record seed, strategy, commands, clock values, tape, violations, and status. Passing runs keep only the seed and summary, since the rest can be regenerated.
- A failure writes a JSON fixture to `regression/fixtures`, replayed on every fast run.

**Provisional tiers:** smoke 100 games, extended 10,000, stress 100,000, long-running 1,000,000 when justified. Fix them after profiling. Larger tiers are split by seed range.

Endgame, fallback, and timeout branches rely on fixtures, not on random games reaching them. Simulations also report how often each of the 29 edges was reached.

## 10. Benchmarks

- Games and accepted transitions per second, average transitions per game, completion and truncation rates.
- Initialization, validation, observation, and legal-action speed.
- Heap use over a long run.
- Report Node version, machine, seed range, and strategy with each result.

Invariant checks are always on in the public API. A separate profile may measure their cost, but no unchecked mode is exported. Results stay informational until a stable machine baseline exists.

## 11. Mutation testing

**Seeded defects.** `mutants/defects.json` lists exact source replacements. The runner applies each to a temporary copy and requires the fast suite to fail. A replacement that no longer matches exactly once is an error, so the list cannot go stale unnoticed.

1. Swap request success and failure
2. Remove the same-set possession check
3. Allow teammate requests
4. Change deadline `<` to `<=`, and timeout `>=` to `>`
5. Award an incorrect declaration to the declaring team
6. Append an award twice
7. Remove the phase guard
8. Change the majority to one or three
9. Leave declared cards in hands
10. Put another player's hand in an observation
11. Do not finish at five points
12. Deduct scheduler delay on cancellation
13. Draw endgame fallback from volunteers only
14. Return different errors for holder and non-holder vote targets
15. Keep a round open after a three-way split
16. Accept an empty-handed teammate as a declared owner
17. Publish the fallback pool or its size

All must be detected. Stryker then runs on validation, requests, declarations, voting, timers, lifecycle, and observations. Surviving mutants in those modules are reviewed individually; there is no aggregate score target.

## 12. Requirements traceability

Format: rule | module | unit | integration | boundaries | invariants or properties | failure behavior. Test names refer to section 5. During implementation each test title carries its ID, and a contract test fails if any ID below has no test.

- **R1 Configuration** | ruleset | catalog | normal-play | all limits | counts | `INVALID_INITIALIZATION`
- **R2 Teams and seating** | initialize | initialization | normal-play | 5/7 players, 4-2 teams | roster unchanged | `INVALID_INITIALIZATION`
- **R3 Deck and sets** | catalog | catalog | normal-play | set 9, jokers | 54 cards, nine disjoint sets | `INVALID_CARD`, `INVALID_SET`
- **R4 Initialization** | initialize, randomness | initialization, randomness | replay | 53/54 words, rejected words | card conservation | `RANDOMNESS_EXHAUSTED`, `INVALID_INPUT`
- **R5 Scoring and objective** | declarations, lifecycle | settlement | terminal | 5-0 to 5-4, both teams | score equals awards | `GAME_FINISHED`
- **R6.0 One active player, no pass** | transition | lifecycle | normal-play | no legal request | one active player | `UNAUTHORIZED_ACTOR`, `INVALID_INPUT`
- **R6.1 Request validity** | requests | requests | normal-play | each condition, pairs | rejection preserves state | section 4 mapping
- **R6.2 Successful request** | requests, lifecycle | requests | normal-play, endgame | target's last card | one card moved | n/a
- **R6.3 Failed request** | requests | requests | normal-play | target with one card | no card moved | n/a
- **R6.4 Invalid request** | validation | requests | races | near deadline | no timer reset, no leak | `EngineError` only
- **R7.1 Declaration eligibility** | declarations | declarations | normal-play | one card held | declarer holds a card | `DECLARATION_NOT_ELIGIBLE`
- **R7.2 Set selection** | declarations, timers | declarations, timers | normal-play | 9,999/10,000 ms; R around 10 s | no lock before selection | `INVALID_SET`, `DEADLINE_EXPIRED`
- **R7.3 Assignment** | declarations | declarations | normal-play | 1-6 held; empty teammates (A4); 59,999/60,000 ms | locked set unchanged | `INVALID_ASSIGNMENT`
- **R7.4 Outcomes** | declarations | declarations | normal-play | all mappings, all opponent splits | one award | wrong claim is accepted
- **R7.5 Resolution** | declarations, lifecycle | settlement | terminal | cards on both teams | six cards removed once | `STALE_PHASE` on repeat
- **R8 Complete sets in one hand** | observations, requests | declarations | normal-play | six-card hand | declaration available | `ILLEGAL_REQUEST`
- **R9.1 Empty hands** | validation | requests, voting | normal-play | zero cards | no empty active player | `INVALID_TARGET`
- **R9.2 Teammate selection** | lifecycle | lifecycle | normal-play | one eligible teammate | outgoing player empty | `INVALID_TARGET`
- **R9.3 Team empty** | lifecycle | lifecycle | endgame | four entry routes | winner checked first | requests rejected
- **R10.1 Question timer** | timers | timers | normal-play | 29,999/30,000 ms | one deadline | `DEADLINE_EXPIRED`
- **R10.2 Question timeout** | timers, voting | timers | turn-vote | exact deadline, late callback | cards and score unchanged | `DEADLINE_NOT_REACHED`
- **R10.3 Selection timer** | timers | timers | turn-vote | R table | time never increases | `DEADLINE_EXPIRED`
- **R10.4 Assignment timer** | timers | timers | terminal, endgame | both modes | one award | `DEADLINE_EXPIRED`
- **R10.5 Deadline enforcement** | validation | timers | races | equality | resolves once | `STALE_PHASE`
- **R11.0 Final stage** | lifecycle | lifecycle | endgame | either team empty | one team holds all cards | `INVALID_PHASE`
- **R11.1 Set initiation** | voting | voting | endgame, races | holder and non-holder | one locked set | `DECLARATION_NOT_ELIGIBLE`
- **R11.2 Volunteering** | voting, observations | voting | endgame | zero, one, many | volunteers are holders | `ALREADY_VOLUNTEERED`
- **R11.3 Declarer choice** | voting, randomness | voting | endgame | no volunteers | declarer is a holder | `UNAUTHORIZED_ACTOR`
- **R12.1 Voting rules** | voting | voting | turn-vote, races | all ballot patterns, split in each round (A2) | one ballot each | `ALREADY_VOTED`, `RANDOMNESS_EXHAUSTED`
- **R12.2 Timeout candidates** | voting | voting | turn-vote | one eligible | candidate has cards | `INVALID_CANDIDATE`
- **R12.3 Endgame candidates** | voting | voting | endgame | non-volunteer fallback | pool stays private | `INVALID_CANDIDATE`, same for all
- **R13.1 Visible information** | observations | allowlist | all | every phase | allowlist | n/a
- **R13.2 Hidden information** | observations | isolation-pairs, leak-scan | all | every phase | paired views identical | programmer error if not in roster
- **R13.3 Communication limits** | observations | allowlist | endgame | volunteer signal only | no card detail | player conduct is outside the engine
- **R13.4 Human and AI parity** | actions, observations | public-api | simulation | n/a | one action path | same errors
- **R14 Termination and reveal** | lifecycle, observations | settlement | terminal | cards remaining | final state frozen | `GAME_FINISHED`
- **R15 Operations** | index, transition | public-api | races | n/a | matrix | authentication and storage deferred to Convex
- **R16 Invariants 1-22** | invariants | one broken state per invariant | all | n/a | all | `INVARIANT_VIOLATION`
- **R17 Acceptance scenarios** | all | n/a | one named test per row | per row | all | per row
- **R18 Deferred policies** | timers | timers | endgame | untimed phases | no deadline | `INVALID_PHASE`

## 13. High-risk edge cases

- The fifth point also empties the declarer or a team: finish, with no further routing.
- A declaration empties the declarer and their whole team: endgame, not teammate selection.
- An incorrect declaration empties the opposing team by removing their cards.
- At 4-4, the last set decides the game, possibly for the empty team.
- A cancelled selection with exactly 10,000 ms saved.
- A timeout and an action sharing one timestamp.
- A volunteer registering in round three just before expiry, then fallback choosing someone else.
- A ballot cast before any volunteer exists.
- A vote for an eligible holder who has not volunteered.
- A third split ballot arriving at the same timestamp as the round timeout.
- A locked set with no legal submission because both teammates are empty-handed.
- A successful request that takes the final card of the opposing team.
- A declarer who holds all six cards, leaving nothing to assign.
- A fallback tape that runs out: no change, and a retry with more words succeeds.
- A late callback from round one arriving in round two.
- A returned view that shares an array with state.

## 14. Dependencies

All are development-only and belong to the engine package. The engine has no runtime dependencies. Published requirements were checked against this repo on Vite 8 and Node.

- **vitest 5.1:** test runner. Accepts Vite 8.
- **fast-check 5.0:** generated command sequences with automatic shrinking, which would be costly to write by hand.
- **@stryker-mutator/core and vitest-runner 10.2:** measure whether tests catch defects. Install at step 10, not before.

Not added: a benchmark library, a TypeScript script runner, or a coverage tool. Simulation and benchmark scripts use Node's built-in type stripping.

This machine runs Node 22.20, while `package.json` requires 24 or later. The tools support both, but benchmarks and CI should use Node 24.

## 15. CI strategy

GitHub Actions is approved as the CI host. The npm scripts define the tiers and the workflows only call them, on Node 24: `ci.yml` for pull requests and `engine-extended.yml` for scheduled and manual runs. Neither workflow deploys or needs secrets.

- **Every development run, `npm test`:** unit, integration, state machine, contract, security, regression, fixed-seed properties, and 100 smoke games.
- **Pull requests:** the above plus typecheck, lint, format check, frontend build, and `test:extended` with a fresh logged seed.
- **Scheduled or manual, `test:stress`:** sharded seed ranges, uploading any failure fixture.
- **Scheduled or manual, `test:mutation`:** seeded defects, then Stryker. Also run before the engine is declared complete.
- **Scheduled or manual, `bench`:** results saved for comparison, never blocking.

## 16. Documentation

- [docs/GAME_ENGINE.md](docs/GAME_ENGINE.md): record A1-A5 in sections 7, 8.4, 8.5, 8.9, 8.10, 9.2, and 12.
- [docs/GAME_FLOWS.md](docs/GAME_FLOWS.md): update the voting and assignment diagrams for A2 and A4.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): engine package, host/client split, and GitHub Actions.
- [docs/ROADMAP.md](docs/ROADMAP.md): mark the rules specification and engine status.
- [README.md](README.md): test commands, and remove the "pending" label from the rules link.

## 17. Definition of done

- A1-A5 are implemented, tested, and recorded in GAME_ENGINE.md; deferred policies remain documented and unimplemented.
- Every rule ID in section 12 has passing tests.
- All 81 matrix cells and 29 edges are tested.
- Timer boundaries, isolation, error parity, and leak scans pass.
- Legal actions are sound and complete.
- Properties, replay, and checkpoint resume pass.
- Smoke and extended simulations report zero invariant violations, and truncated games report no outcome.
- All 17 seeded defects are detected, and surviving Stryker mutants in high-risk modules are reviewed.
- Package boundary tests pass, and the engine has no runtime dependencies.
- Typecheck, lint, format check, and the frontend build pass.
- No Convex, React gameplay, or Python code was added, and RULES.md is unchanged unless the A4 wording is separately approved.
