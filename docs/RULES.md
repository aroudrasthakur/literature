# Literature - Game Rules

**Version:** 1.2  
**Scope:** Six-player Literature, using the project's custom ruleset.  
**Purpose:** Authoritative gameplay specification for the deterministic TypeScript game engine, Convex backend operations, frontend interactions, and future AI agents.

The rules in this document take precedence over traditional Literature variants. Do not introduce additional gameplay mechanics without approval.

## 1. Game Configuration

| Parameter                          | Value        |
| ---------------------------------- | ------------ |
| Players                            | 6            |
| Teams                              | 2            |
| Players per team                   | 3            |
| Cards                              | 54           |
| Cards per player at initialization | 9            |
| Sets                               | 9            |
| Cards per set                      | 6            |
| Points per resolved set            | 1            |
| Winning score                      | 5            |
| Question time limit                | 30 seconds   |
| Teammate-selection time limit      | 30 seconds   |
| Endgame-initiation time limit      | 30 seconds   |
| Declaration set-selection limit    | 10 seconds   |
| Declaration assignment time limit  | 60 seconds   |
| Voting round duration              | 60 seconds   |
| Maximum unresolved voting rounds   | 3            |
| Draws                              | Not possible |

Human and AI players follow the same game rules and information restrictions.

## 2. Players, Teams and Seating

- Six players are divided into two teams of three.
- Players sit around the table in alternating team order.
- For example, the six seats can be represented as A1, B1, A2, B2, A3, B3.
- Seating does not determine the next active player. Turn ownership changes according to the request, declaration and voting rules.
- Teammates may not directly communicate private card information to one another, except for the narrowly permitted endgame volunteering described in Section 11.

## 3. Deck and Sets

The deck contains all 52 standard playing cards plus two distinct jokers: one red joker and one black joker.

No card is removed from the deck before the game begins. The four eights and both jokers form the ninth set.

| Set ID | Set name          | Six cards                                                                   |
| ------ | ----------------- | --------------------------------------------------------------------------- |
| 1      | Low Spades        | 2, 3, 4, 5, 6, 7 of spades                                                  |
| 2      | Low Clubs         | 2, 3, 4, 5, 6, 7 of clubs                                                   |
| 3      | Low Hearts        | 2, 3, 4, 5, 6, 7 of hearts                                                  |
| 4      | Low Diamonds      | 2, 3, 4, 5, 6, 7 of diamonds                                                |
| 5      | High Spades       | 9, 10, J, Q, K, A of spades                                                 |
| 6      | High Clubs        | 9, 10, J, Q, K, A of clubs                                                  |
| 7      | High Hearts       | 9, 10, J, Q, K, A of hearts                                                 |
| 8      | High Diamonds     | 9, 10, J, Q, K, A of diamonds                                               |
| 9      | Eights and Jokers | 8 of clubs, 8 of hearts, 8 of diamonds, 8 of spades, red joker, black joker |

Each card belongs to exactly one set. Set 9 follows the same request, declaration, removal and scoring rules as every other set. Jokers are distinct cards, not wildcards.

## 4. Game Initialization

1. Verify that six players and two valid teams are present.
2. Shuffle the complete 54-card deck.
3. Deal nine cards to each player.
4. Assign each card to exactly one player.
5. Initialize both team scores to zero.
6. Mark all nine sets as unresolved.
7. Randomly select one of the six players as the starting player.
8. Start that player's 30-second question timer.

The shuffle and starting-player selection must be controlled by the authoritative backend or seeded simulation environment, not selected by the frontend. The complete deck order and other players' hands must remain private during gameplay.

## 5. Objective and Scoring

The objective is to be the first team to win five complete sets.

- A set contains exactly six cards.
- Cards within a set may be distributed among multiple members of the same team.
- A declaration is the only way to resolve a set.
- Every resolved set is awarded to exactly one team and is worth one point.
- An incorrect declaration or a timed-out assignment stage awards the selected set to the opposing team. Expiration of the initial set-selection stage cancels the declaration attempt without awarding a point.
- No set is voided, shared, or scored twice.
- As soon as either team reaches five points, the game ends immediately.

A final score of 5-0, 5-1, 5-2, 5-3, or 5-4 is valid, as are the corresponding scores with the teams reversed. Remaining unresolved sets are not played.

## 6. Normal Gameplay

During normal gameplay, exactly one player is active at a time.

The active player may:

1. Request a card from an eligible opponent.
2. Open declaration set selection, then select an eligible set within 10 seconds.

A player cannot arbitrarily pass their turn. Turn transfers occur through the specified gameplay rules.

### 6.1 Request Validation

A card request is valid if and only if all of the following are true:

- The game is in normal gameplay and has not ended.
- The requester is the active player.
- The requester has at least one card in the requested card's set.
- The requester does not already possess the requested card.
- The requested card belongs to an unresolved set.
- The target is a member of the opposing team.
- The target has at least one card in hand.
- No declaration, vote, or other mandatory transition is currently in progress.
- The request is submitted within the current question timer.

The interface must prevent requests for cards already held by the requester. The backend must independently enforce all validation conditions.

A player does not need to know whether the targeted opponent possesses the requested card. The backend must not reveal ownership through the legal-action interface or reject a valid request simply because the target does not hold the card.

### 6.2 Successful Request

If the targeted opponent possesses the requested card:

1. Transfer that card from the opponent's hand to the requester's hand.
2. Publish the request and its successful outcome.
3. Re-evaluate the game state, including whether a team has run out of cards.
4. If normal gameplay continues, the requester remains active and receives a fresh 30-second question timer.

If the opponent loses their last card, they are no longer a valid request target.

### 6.3 Unsuccessful Request

If the targeted opponent does not possess the requested card:

1. No card ownership changes.
2. Publish the request and its unsuccessful outcome.
3. Make the targeted opponent the new active player.
4. Start a fresh 30-second question timer.

The target cannot refuse a transfer when they possess the requested card. The backend determines the outcome automatically.

### 6.4 Invalid Requests

Invalid requests are prevented in the interface and rejected by the backend.

- No cards change ownership.
- No score changes.
- No turn transfer occurs.
- Invalid requests do not refresh the timer.
- No hidden information is disclosed.

A player's ability to request a card is determined by their legitimate hand and public information, never by the actual hidden owner of the requested card.

## 7. Declaring a Set

A declaration is an assertion that the declaring player's team owns all six cards of a particular set, together with the exact owner of each card.

### 7.1 Normal Declaration Eligibility

During normal gameplay, a player can open declaration set selection only if:

- They are the active player.
- They possess at least one card belonging to an unresolved set.
- No other declaration, set-selection stage, vote, or mandatory transition is in progress.
- They open selection before the question timer expires.

To select a particular set, they must personally possess at least one card from that set, the set must be unresolved, and their selection must be accepted within the 10-second selection window.

A declaration may be attempted even when the player does not possess all six cards. They must infer the ownership of the other cards from their memory of gameplay.

Players with an empty hand cannot declare a set, because they do not possess any card from any set.

During the final declaration stage, the normal active-player restriction is replaced by the endgame declarer-selection procedure. The requirement to possess at least one card from the set still applies.

### 7.2 Stage One: Set Selection (10 Seconds)

1. The active player initiates a declaration attempt without specifying a set.
2. Suspend the current question timer and record its remaining time.
3. Start a separate 10-second set-selection timer.
4. Show only eligible sets to the declaring player. Do not reveal their private eligibility list to other players.
5. The declaring player must select one eligible unresolved set before the deadline.
6. A valid selection locks that set, ends the selection timer, and immediately starts the 60-second assignment timer.

If no valid selection is accepted within 10 seconds:

- Cancel the declaration attempt. No set is selected, locked, resolved, or awarded.
- Do not reveal a card, alter ownership, award points, or transfer the turn solely because selection expired.
- Resume the same active player's normal turn, deducting the elapsed set-selection time from the question time remaining when selection began. The resumed time is never below zero.
- If no question time remains after this deduction, immediately apply the normal question-timeout voting procedure instead of starting another selection or question.
- The player may otherwise continue requesting cards or make another declaration attempt using their remaining question time. Repeated expired attempts cannot extend their turn.

For example, if the question timer had 22 seconds remaining when selection began and selection expires after 10 seconds, resume with 12 seconds. If it had 6 seconds remaining, immediately resolve a question timeout on cancellation.

A rejected or ineligible set selection does not restart the 10-second timer. Selection expiration and assignment expiration are distinct outcomes. Once a valid set is selected, the declaration is committed and cannot be cancelled to avoid a penalty.

**Endgame exception:** The set is selected and locked during endgame vote initiation (Section 11.1), before a declarer is chosen. The selected declarer skips this 10-second stage and starts the 60-second assignment timer for the already locked set.

### 7.3 Stage Two: Declaration Assignments (60 Seconds)

The declaration must identify exactly one owner for each of the six distinct cards in the selected set.

- Every declared owner must be a member of the declaring player's team.
- The declarer's own cards in the selected set must be automatically assigned to them.
- Cards not held by the declarer must be manually assigned to one of their two teammates.
- An empty-handed teammate cannot be selected as the owner of any card.
- The interface must prevent assigning a known self-owned card to a teammate or assigning a card not held by the declarer to themselves.
- All six cards must be assigned before submission.
- Ownership of teammates' or opponents' unknown cards must not be validated or exposed before the declaration is submitted.

A valid set selection in normal gameplay, or the selection of the endgame declarer for an already locked set, begins the independent 60-second assignment timer. The question timer does not run during the assignment stage.

Once the set is locked, the declaration must be completed or resolved by assignment timeout. It cannot be cancelled or changed to another set to evade the incorrect-declaration penalty.

### 7.4 Declaration Outcomes

| Outcome                                                                                 | Award                                          |
| --------------------------------------------------------------------------------------- | ---------------------------------------------- |
| All six assigned owners match the actual owners                                         | Declaring team wins the set                    |
| At least one of the six cards is held by the opposing team                              | Opposing team wins the set                     |
| Declaring team owns all six cards, but at least one ownership assignment is wrong       | Opposing team wins the set                     |
| Assignment timer expires before a complete, validly structured declaration is submitted | Opposing team wins the set                     |
| Set-selection timer expires before selection                                            | Declaration cancelled; no set or point awarded |

There is no partial credit and no second attempt for the same set after resolution. A cancelled pre-selection attempt does not resolve a set.

A structurally invalid submission is not a correct declaration: reject malformed input without revealing whether any assignment was true. The assignment timer continues until an accepted complete submission or timeout.

### 7.5 Resolving a Declaration

For both correct and incorrect declarations, including assignment timeout after a set is locked:

1. Determine the winning team for the set.
2. Remove all six cards in the selected set from their actual owners' hands.
3. Mark the set as resolved.
4. Place the complete set in the winning team's public table area.
5. Award exactly one point to that team.
6. Check whether either team has reached five points.
7. If a winner exists, terminate the game immediately.
8. Otherwise, re-evaluate empty hands, team card counts and whether the final declaration stage must begin.
9. If normal gameplay continues and the declaring player still has cards, they retain the turn and receive a fresh 30-second question timer.

The six cards are removed from active play regardless of which team physically held them or which team receives the point. A resolved set cannot be requested or declared again.

## 8. Complete Sets Already Held by One Player

A player who personally holds all six cards of a set is not required to declare it immediately if they still have other legal card requests available.

If a player has no legal card request because every set represented in their hand is fully held by them, their only normal gameplay option is to declare one of those completed sets.

For example, if their hand contains exactly six cards and those cards form one complete set, they must declare that set to continue. They cannot request a card they already own or pass voluntarily.

The applicable timers and timeout procedures still apply, including the 10-second selection window.

## 9. Empty Hands and Turn Transfer

### 9.1 Individual Player Has No Cards

- A player with no cards cannot be targeted for a request.
- They cannot make a normal card request.
- They cannot declare any set.
- They remain a member of their team and may participate in the agreed team voting processes.

### 9.2 Active Player Runs Out of Cards During a Declaration

If normal gameplay continues after the active player loses their last card:

1. If one team has no remaining cards, transition to the final declaration stage instead.
2. Otherwise, the outgoing active player selects a teammate who still has at least one card.
3. The selected teammate becomes the active player and receives a fresh 30-second question timer.

If there is only one eligible teammate, that teammate is the only valid selection. No turn may be assigned to an empty-handed player.

The outgoing player has 30 seconds to select an eligible teammate. If no valid selection is accepted before that deadline, the authoritative game operation selects a random eligible teammate and announces the selection as random. The selected teammate then receives a fresh 30-second question timer.

### 9.3 Team Runs Out of Cards

After every successful card transfer and every resolved declaration, check whether either team has no cards remaining across all three hands.

If so, and if neither team has already reached five points, enter the final declaration stage.

Victory checking takes priority over any further turn transfer, selection or voting.

## 10. Timers and Normal Turn Timeout

### 10.1 Question Timer

- A question timer lasts 30 seconds.
- The timer starts when a player becomes active.
- A successful request resets the same player's timer to 30 seconds.
- An unsuccessful request starts a fresh 30-second timer for the targeted opponent.
- Suspend the question timer when set selection opens. If the selection expires, deduct the elapsed selection time from the previously remaining question time as specified in Section 7.2. No fresh 30-second timer is granted by cancellation.
- If a valid set is selected, the question timer stays suspended during the assignment stage.
- After a declaration resolves, if the same player remains active in normal gameplay, start a fresh 30-second question timer.
- Invalid requests do not reset the question timer.

### 10.2 Question Timeout

If the active player fails to initiate eligible set selection or submit a valid request before the question timer expires, or if cancellation exhausts the remaining question time:

1. Their turn ends.
2. The opposing team begins a vote to select which of its eligible teammates receives the next turn.
3. Only opponents with at least one card may receive that turn.
4. Once a candidate is selected, they become the active player and receive a fresh 30-second question timer.

Question timeout does not change ownership of any card or award any point.

### 10.3 Set-Selection Timer

- Each normal declaration attempt begins with an independent 10-second selection timer.
- A valid selection stops this timer and starts the assignment timer.
- If the selection timer expires without a valid selection, cancel the attempt without a set or score change.
- Deduct elapsed selection time from the suspended question timer on cancellation. If the resulting time is zero, immediately apply the normal question-timeout procedure.
- The endgame set is chosen and locked before voting for a declarer, so it does not have an additional set-selection timer.

### 10.4 Declaration Assignment Timer

- Each locked declaration has its own independent 60-second assignment timer.
- Editing assignments does not refresh this timer.
- The assignment timer does not consume the question timer.
- If a complete submission is not accepted before the deadline, resolve the declaration as incorrect.
- Award the selected set to the opposing team, remove its six cards, and follow the normal victory and lifecycle checks.

The same assignment timeout and penalty apply in the final declaration stage.

### 10.5 Deadline Enforcement

The server enforces deadlines. Frontend countdowns are display-only and cannot extend a timer.

Stale submissions, duplicate requests, expired actions and scheduled timeout callbacks must not produce multiple state changes. At the deadline, an already expired action is rejected; the corresponding timeout resolves exactly once.

## 11. Final Declaration Stage

The final declaration stage begins when one team has no cards remaining and neither team has already won.

Let the team with remaining cards be the remaining team and the other team be the empty team.

All unresolved cards are now held by the remaining team. They must still identify the exact owner of every card to score.

- Normal card requests and question timers are disabled.
- The remaining team must manually declare unresolved sets.
- An incorrect or timed-out declaration awards the set to the empty team.
- The empty team can still win the game.
- The standard possession requirement applies: a declarer must hold at least one card from the particular set.
- Declarations are processed sequentially, with only one set and one declarer active at a time.
- Different players may declare different unresolved sets; one player may also declare multiple eligible sets over the course of the stage.
- A single set can never have multiple simultaneous declarers.
- Stop immediately when either team reaches five points.

### 11.1 Selecting the Next Set

Any member of the remaining team who holds at least one card in an unresolved set may initiate voting for that set.

The remaining team has 30 seconds to initiate a vote after the endgame idle stage begins or resumes. If nobody initiates before that deadline, the authoritative game operation locks the lowest-numbered unresolved set that at least one remaining-team player holds and starts the endgame vote for that set.

- The first valid initiation accepted by the authoritative game operation locks that particular set for selection and declaration.
- No second set may start voting or enter declaration while the selected set is locked.
- The initiator must genuinely hold at least one card belonging to the requested set.
- Once resolved, the lock is released and the process repeats if no team has won.

### 11.2 Volunteering and Private Eligibility

A player may volunteer to declare the locked set only if they personally possess at least one card from it.

- The backend privately validates this eligibility.
- The interface must not expose a list of all holders or automatically reveal who is eligible.
- Players who voluntarily nominate themselves may be shown as candidates. Their specific cards remain private.
- Initiating a vote for a set and volunteering are permitted, limited signals of eligibility; they do not authorize further card-related communication.
- No player may reveal card ranks, suits or exact ownership assignments to help another player declare.

### 11.3 Selecting the Declarer

The remaining team votes for a volunteer using the voting rules in Section 12.

If there is no majority after three voting rounds, including the case where nobody volunteers, the backend selects a random eligible holder of the locked set.

At all times, only the selected declarer may start and submit the declaration for that set. Do not reveal the unselected eligible holders.

Selection immediately initiates the assignment stage for the already locked set and starts the selected player's 60-second assignment timer. No additional 10-second set-selection window is required. The declaration is resolved using the same correctness and penalty rules as normal gameplay.

## 12. Voting

Voting is used for:

1. Selecting an opponent to receive a turn after a normal question timeout.
2. Selecting a declarer for a locked unresolved set during the final declaration stage.

### 12.1 Voting Rules

- The relevant team of three is the voting team.
- Each teammate receives one vote per round, including themselves if they are an eligible candidate.
- A candidate must be eligible for the purpose of that vote.
- A majority requires at least two valid votes for the same candidate.
- Each voting round lasts a maximum of 60 seconds.
- When a candidate reaches two accepted votes, the vote can resolve immediately.
- If no candidate receives a majority by the end of a round, restart voting with a fresh 60-second round.
- Voting may restart twice, for a maximum of three unsuccessful rounds in total.
- If no majority is reached after all three rounds, select a random eligible player.
- Votes do not award points or change card ownership.
- A player cannot vote more than once in the same round.
- Votes from earlier rounds do not carry into a new round.

A lack of a majority due to abstention, missing votes or a three-way tie counts as an unsuccessful round.

### 12.2 Question Timeout Candidates

For a question-timeout vote, the voting team is the opposing team of the player whose question timer expired.

Eligible candidates are members of that team with at least one card. If a random fallback is needed, select from those eligible players.

Other players' total card counts are public, so this eligibility does not reveal private card identities.

### 12.3 Final Declaration Candidates

For a final declaration vote, the voting team is the remaining team.

Players may voluntarily become candidates if they hold a card from the locked set. Votes target volunteers. A volunteered candidate must still satisfy the possession requirement when selected.

If all three rounds fail, the backend randomly selects from the remaining team's actual eligible holders of the locked set, including when no candidate volunteers. The fallback must not reveal any additional player ownership information.

The random selection is backend-authoritative. In a seeded simulator it must be reproducible.

## 13. Public and Private Information

Literature is a hidden-information game with a no-history rule. The backend must distinguish authoritative internal state from each player's authorized observation.

### 13.1 Information Visible During Play

Each player may see:

- Their own current hand.
- Every player's identity, team membership, seating position and total current card count.
- The active player and current authorized timer.
- Team scores.
- The current request, including requester, targeted opponent, requested card and success or failure when resolved.
- The current declaration attempt's permitted public status and timer, the selected set once locked, and its result when resolved.
- The completed sets displayed in the respective winning team areas.
- Public voting state and eligible candidates as allowed by Section 12.

A completed set remains visible in the winning team's area, with all six cards removed from active hands. Earlier ownership assignments are not retained as a public reference.

### 13.2 Information That Must Remain Hidden

Do not expose:

- Teammates' or opponents' private hands.
- Exact ownership of unresolved cards, except information legitimately revealed by the current public action.
- A private set-selection menu, uncommitted selection, or declaration draft that would reveal the declaring player's private information.
- Full request history, past outcomes, prior card locations or earlier ownership assignments.
- The shuffled deck order, internal random seed or other information that enables reconstructing hidden hands.
- Secret eligibility lists in final declaration votes.

When a new request occurs, the previous request must no longer be available through the playable interface. Do not provide a history viewer, note-taking interface, automated deduction hints or replay access while the game is active.

The backend may retain private authoritative events for integrity, deterministic testing, and debugging. They must not be returned to participants during the game.

### 13.3 Communication Restrictions

Players may not:

- Look at teammates' or opponents' hidden hands.
- Ask teammates to transfer a card.
- Directly communicate private card information or assignments.
- Record earlier requests as a memory aid.

Limited voluntary eligibility signals during final declaration voting are an approved exception, not permission to reveal specific cards.

### 13.4 Humans and AI

AI agents use the same game engine and the same authorized observations as human players during gameplay. Their internal memory may retain events they legitimately observed, but they may not query the authoritative hidden state or retrieve a private event history during play.

Training-only privileged information must never be provided to the deployed gameplay policy.

## 14. Game Termination and Final Reveal

When either team reaches five points:

1. Immediately mark the game as finished and identify the winning team.
2. Stop question, set-selection, assignment and voting timers.
3. Reject further gameplay submissions.
4. Reveal all cards remaining in every player's hand to the other players.
5. Preserve the final score and previously resolved team sets.
6. Leave remaining unresolved sets unplayed.

No further declarations are required. No additional points are awarded for the revealed remaining cards.

## 15. Backend Operation Contract

The following operation names describe required behaviors, not fixed Convex function names or database schemas. The game engine must remain independent of Convex-specific APIs.

| Operation                | Authorized actor                     | Expected behavior                                                             |
| ------------------------ | ------------------------------------ | ----------------------------------------------------------------------------- |
| Initialize game          | Authorized game initializer          | Validate seating and teams, shuffle, deal, choose starter and start timer     |
| Request card             | Active player                        | Validate request, determine result, transfer card if successful, update turn  |
| Start declaration        | Active eligible player               | Suspend question timer and start 10-second set-selection stage                |
| Select declaration set   | Active player in selection stage     | Validate possession; lock set and start 60-second assignment timer            |
| Cancel expired selection | Authoritative backend                | Cancel uncommitted attempt; deduct elapsed selection time; resume or time out |
| Submit declaration       | Designated declarer                  | Validate complete input, evaluate correctness, resolve set and score          |
| Choose teammate          | Outgoing active player with no cards | Select an eligible teammate when required                                     |
| Initiate endgame vote    | Eligible holder on remaining team    | Validate and lock one unresolved set                                          |
| Volunteer                | Eligible teammate                    | Add voluntary candidacy without exposing others' eligibility                  |
| Cast vote                | Member of voting team                | Accept one vote per round for an eligible candidate                           |
| Resolve vote             | Authoritative backend                | Resolve majority or advance round, apply random fallback after three failures |
| Handle timeout           | Authoritative backend                | Resolve question, selection, assignment or vote expiration once               |
| Get observation          | Authorized participant               | Return permitted public information and their own hand only                   |
| Finish game              | Authoritative backend                | Lock final state, stop timers and reveal remaining hands                      |

All state-changing operations must authorize the actor, validate the current game phase and reject stale or duplicate submissions. Clients cannot directly update card ownership, scores, turn ownership, vote outcomes or timers.

For production, use an authoritative transactional state transition for each accepted action. Scheduled operations must verify that the relevant timer or round is still active before committing. Training simulations must reuse equivalent rules without depending on a network, database, real-time clock or UI.

## 16. Game State Invariants

The game engine and backend must always enforce:

1. Exactly 54 unique cards exist.
2. Each card belongs to exactly one of nine sets.
3. An unresolved card has exactly one current owner.
4. A resolved card is removed from all hands and appears only in its awarded set.
5. No card is duplicated or lost.
6. Each resolved set has exactly six cards and exactly one winning team.
7. Each team's score equals the number of sets awarded to it.
8. The sum of both scores equals the number of resolved sets.
9. No set is resolved twice.
10. An ongoing game has no team with five points.
11. A completed game has exactly one winner, with five points.
12. At most one active normal-turn player exists.
13. No empty-handed player receives a normal turn or declares a set.
14. At most one declaration attempt is active at a time. In normal gameplay, no set is locked until a valid selection is accepted.
15. At most one voting session is active at a time.
16. Normal question timers do not run concurrently with set-selection, assignment or voting timers. Cancelled selection time is deducted when the question timer resumes.
17. Endgame declarations are sequential.
18. Every transition checks for a winner before continuing play.
19. Participant queries never expose unauthorized hidden information.
20. Human and AI actions obey identical legal-action validation.
21. Selection cancellation never resolves a set or changes a score. Assignment timeout after selection resolves the locked set exactly once.
22. After an accepted set selection, only that locked set can be assigned or resolved until the declaration concludes.

## 17. Acceptance Scenarios

| Scenario                                                                | Expected result                                                            |
| ----------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| Initial deal                                                            | Six players have nine unique cards each                                    |
| Request a card outside all sets represented in own hand                 | Reject without changing state                                              |
| Request a card already held by requester                                | Reject without changing state                                              |
| Request from teammate or empty-handed opponent                          | Reject without changing state                                              |
| Request a joker while holding an eight                                  | Legal if all other conditions pass                                         |
| Request a joker while holding only cards from other sets                | Illegal                                                                    |
| Successful request                                                      | Card transfers, same active player, fresh 30 seconds                       |
| Failed request                                                          | No card transfer, targeted opponent becomes active                         |
| Successful request empties the opposing team's final hand               | Final declaration stage begins if game not finished                        |
| Declare a set without owning a card from it                             | Reject                                                                     |
| Declare during another player's normal turn                             | Reject                                                                     |
| Correct assignment of all six cards                                     | Declaring team scores and set is removed                                   |
| Incorrect teammate assignment                                           | Opposing team scores and set is removed                                    |
| Opponent holds a card in declared set                                   | Opposing team scores and set is removed                                    |
| Open declaration while question timer has 22 seconds left               | Suspend question timer; start 10-second selection timer                    |
| Select eligible set before 10-second deadline                           | Lock set; start fresh 60-second assignment timer                           |
| Attempt to select a set not held by declarer                            | Reject privately; selection timer does not reset                           |
| Set selection expires with 22 seconds originally remaining              | Cancel with no score or card change; same player resumes with 12 seconds   |
| Set selection expires with 6 seconds originally remaining               | Cancel with no score or card change; initiate question-timeout vote        |
| Try to change or cancel a locked declaration                            | Reject; assignment timer continues                                         |
| Incomplete assignment reaches 60 seconds                                | Opposing team scores and set is removed                                    |
| Endgame vote selects a declarer                                         | Locked set is retained; start 60-second assignment timer without selection |
| Declaration resolves and active player still has cards                  | Same player receives fresh 30 seconds                                      |
| Active player loses all cards through a declaration                     | Eligible teammate is selected, unless endgame or victory takes precedence  |
| Teammate selection expires                                              | Random eligible teammate is selected and announced as random               |
| Normal question timer expires                                           | Opposing team votes for next active player; no points awarded              |
| Two teammates vote for same eligible candidate                          | Candidate selected                                                         |
| Three voting rounds end without majority                                | Random eligible candidate selected                                         |
| Endgame initiation by non-holder                                        | Reject without exposing other holders                                      |
| Two endgame sets initiated simultaneously                               | First accepted operation locks its set; reject other initiation            |
| Endgame initiation expires                                              | Lowest-numbered eligible unresolved set is locked and voting starts        |
| No endgame volunteers in three rounds                                   | Randomly select an eligible holder privately                               |
| Endgame declaration by non-selected player                              | Reject                                                                     |
| Incorrect final declaration                                             | Empty team scores                                                          |
| A team reaches five points during normal play or endgame                | Stop all gameplay and reveal remaining hands                               |
| Player attempts to access another player's private hand                 | Reject or return only authorized information                               |
| Player attempts to submit a duplicate declaration or old timer callback | No duplicate scoring or card removal                                       |

## 18. Scope Boundaries

The user-approved gameplay rules above govern the first game version.

The following are application-level policies to be specified separately before implementing the relevant features:

- Guest and account authentication.
- Disconnects, reconnections and player abandonment.
- Room creation, readiness, rematches and team assignment controls.
- Match cancellation, forfeits and conduct moderation.
- Post-game replay retention and availability.

Do not silently invent these behaviors. Account and infrastructure decisions belong in the relevant architecture or application specification rather than changing this ruleset.

### Specification interpretations

The declaration commitment/no-cancellation rule applies only after a valid set selection; the 10-second pre-selection stage cancels on expiry without awarding a point. This version treats expiration as the normal cancellation mechanism and does not introduce a manual cancel action. Endgame declarations skip the selection stage because their set has already been chosen and locked before voting. These interpretations, counting any unresolved vote round (including absent votes) as a failed round, and immediate resolution at majority are intended to make the confirmed rules enforceable. Review any interpretation with the project owner if it differs from the intended physical game.
