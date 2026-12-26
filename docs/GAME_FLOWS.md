# Literature Game Logic Flows (RULES.md v1.2)

Visual companion to [RULES.md](RULES.md). Engine interpretations approved on 2026-12-25 are recorded in [GAME_ENGINE.md](GAME_ENGINE.md): a voting round ends when all three ballots are in without a majority; an empty-handed teammate is not a legal declared owner; a random fallback is announced as random.

## 1. Master Game State Machine

```mermaid
stateDiagram-v2
    state "Game not started" as NotStarted
    state "Normal question turn" as Question
    state "Set selection (10s)" as Selection
    state "Normal assignment (60s)" as Assign
    state "Opponent turn vote (60s per round)" as TurnVote
    state "Select eligible teammate" as Teammate
    state "Evaluate normal game progress" as NormalCheck
    state "Endgame: await set initiation" as EndIdle
    state "Endgame: vote for locked set" as EndVote
    state "Endgame assignment (60s)" as EndAssign
    state "Evaluate endgame score" as EndCheck
    state "Finished: reveal remaining hands" as Finished

    [*] --> NotStarted
    NotStarted --> Question: Valid initialization and random starter
    Question --> Question: Failed valid request gives target a fresh turn
    Question --> Question: Rejected input leaves deadline unchanged
    Question --> NormalCheck: Successful request / transfer card
    Question --> Selection: Eligible declaration initiation
    Question --> TurnVote: Question deadline
    Selection --> Selection: Reject invalid selection
    Selection --> Question: No selection / deduct elapsed time and resume if positive
    Selection --> TurnVote: No selection / remaining question time exhausted
    Selection --> Assign: Valid selection / lock set
    Assign --> Assign: Reject malformed submission
    Assign --> NormalCheck: Complete assignment or assignment deadline / resolve set
    NormalCheck --> Finished: Either score reaches 5
    NormalCheck --> EndIdle: No winner and one team has no cards
    NormalCheck --> Teammate: Both teams have cards and active player is empty
    NormalCheck --> Question: Both teams have cards and active player has cards
    Teammate --> Question: Eligible teammate selected
    Teammate --> Question: Deadline / random eligible teammate announced as random
    Teammate --> Teammate: Invalid choice rejected
    TurnVote --> TurnVote: No majority; next round on deadline or third ballot if below 3
    TurnVote --> Question: Majority or random eligible fallback
    EndIdle --> EndVote: First eligible initiation locks one set
    EndIdle --> EndVote: Deadline / lock lowest eligible unresolved set
    EndIdle --> EndIdle: Reject invalid initiation
    EndVote --> EndVote: Volunteer / vote / next round on deadline or third ballot
    EndVote --> EndAssign: Majority or random eligible holder
    EndAssign --> EndAssign: Reject malformed submission
    EndAssign --> EndCheck: Complete assignment or assignment deadline / resolve set
    EndCheck --> Finished: Either score reaches 5
    EndCheck --> EndIdle: No winner / release set lock
    Finished --> [*]
```

## 2. Deck Construction and Game Initialization

```mermaid
flowchart TD
    A(["Initialize game"]) --> B{"Exactly 6 players,<br/>two teams of 3,<br/>alternating seating?"}
    B -->|No| X["Reject initialization<br/>No game started"]
    B -->|Yes| C["Create 52 standard cards<br/>+ red joker + black joker"]
    C --> D["Build four low sets: ranks 2-7<br/>and four high sets: ranks 9-A"]
    D --> E["Build set 9: four eights<br/>+ two distinct jokers"]
    E --> F{"54 unique cards,<br/>9 disjoint sets of 6?"}
    F -->|No| X
    F -->|Yes| G["Shuffle using authoritative randomness"]
    G --> H["Deal 9 cards to each player"]
    H --> I["Set both scores to 0<br/>All 9 sets unresolved"]
    I --> J["Randomly select first active player"]
    J --> K["Start 30-second question timer"]
    K --> L(["Enter normal gameplay"])
```

## 3. Available Actions During a Normal Turn

```mermaid
flowchart TD
    A(["Normal question turn"]) --> B["Compute legal requests from own hand,<br/>unresolved sets, opponents and public card counts"]
    B --> C["Compute privately eligible declaration sets<br/>Own at least one card in the set"]
    C --> D{"Any legal request?"}
    D -->|Yes| E["Player may request a card<br/>or open declaration selection"]
    D -->|No| F["Player must declare to advance<br/>No voluntary pass"]
    E --> G{"Next event"}
    F --> G
    G -->|Valid card request| H["Request resolution (Diagram 5)"]
    G -->|Open declaration| I["10-second selection (Diagram 6)"]
    G -->|Question deadline| J["Opponent voting (Diagram 10)"]
    G -->|Invalid or unavailable action| K["Reject; no change; original timer continues"]
    K --> G
```

## 4. Card Request Validation

```mermaid
flowchart TD
    A(["Receive request: actor, card, target"]) --> B{"Game in normal question phase<br/>and not finished?"}
    B -->|No| X["Reject without state change"]
    B -->|Yes| C{"Actor is current active player,<br/>request before deadline?"}
    C -->|No| X
    C -->|Yes| D{"Card exists and its set<br/>is unresolved?"}
    D -->|No| X
    D -->|Yes| E{"Actor holds at least one other<br/>card in requested card's set?"}
    E -->|No| X
    E -->|Yes| F{"Actor already owns requested card?"}
    F -->|Yes| X
    F -->|No| G{"Target is an opponent<br/>with at least one card?"}
    G -->|No| X
    G -->|Yes| H{"No other active selection,<br/>declaration, vote or transition?"}
    H -->|No| X
    H -->|Yes| I["Accept request; only now<br/>check actual target ownership"]
    X --> R(["Original turn and deadline unchanged;<br/>no hidden information disclosed"])
    I --> J(["Resolve valid request"])
```

## 5. Successful and Unsuccessful Card Requests

```mermaid
flowchart TD
    A(["Accepted valid request"]) --> B{"Target actually holds<br/>requested card?"}
    B -->|Yes| C["Transfer requested card<br/>from target to requester"]
    C --> D["Publish current request<br/>and successful outcome"]
    D --> E{"Either team has<br/>zero total cards?"}
    E -->|Yes| F(["Enter final declaration stage<br/>Diagram 13"])
    E -->|No| G["Requester remains active"]
    G --> H["Start fresh 30-second question timer"]
    H --> K(["Next normal question turn"])
    B -->|No| I["No card ownership or score changes<br/>Publish unsuccessful outcome"]
    I --> J["Target becomes active"]
    J --> H
```

## 6. Declaration Initiation and 10-Second Set Selection

```mermaid
flowchart TD
    A(["Active player opens declaration"]) --> B{"Normal question phase,<br/>before deadline, actor active,<br/>at least one eligible set?"}
    B -->|No| X(["Reject; original question timer continues"])
    B -->|Yes| C["Save remaining question time R<br/>Suspend question timer"]
    C --> D["Start 10-second selection timer<br/>No set locked yet"]
    D --> E["Privately display unresolved sets<br/>in which actor owns at least one card"]
    E --> F{"Next event"}
    F -->|Selection before deadline| G{"Selected set unresolved<br/>and actor owns a card in it?"}
    G -->|No| H["Reject privately<br/>Do not restart selection timer"]
    H --> F
    G -->|Yes| I["Lock selected set<br/>Stop selection timer"]
    I --> J["Auto-assign declarer's own cards<br/>Start 60-second assignment timer"]
    J --> K(["Assignment stage (Diagram 7)"])
    F -->|Selection expires| L["Cancel uncommitted declaration<br/>No set resolved, no points or card changes"]
    L --> M["Remaining question time =<br/>max(0, R - elapsed selection time)"]
    M --> N{"Remaining time positive?"}
    N -->|Yes| O["Resume same player with remaining time<br/>Example: 22 - 10 = 12 seconds"]
    O --> P(["Normal question turn"])
    N -->|No| Q["Question timeout<br/>Example: 6 - 10 = 0 seconds"]
    Q --> S(["Opponent voting (Diagram 10)"])
```

## 7. Declaration Assignment, Validation and Timeout

```mermaid
flowchart TD
    A(["One locked set and authorized declarer"]) --> B["60-second assignment timer running<br/>Normal question timer suspended or disabled"]
    B --> C["Auto-assign declarer's actual cards in set<br/>Manually assign remaining cards to teammates<br/>who hold at least one card"]
    C --> D{"Next event"}
    D -->|Edit assignments| C
    D -->|Change set or cancel| E["Reject; keep locked set<br/>Assignment timer unchanged"]
    E --> D
    D -->|Submit before deadline| F{"Authorized actor and phase,<br/>exactly six distinct cards,<br/>one own-team owner per card,<br/>self assignments match own hand,<br/>no owner is an empty-handed teammate?"}
    F -->|No| G["Reject malformed input privately<br/>No ownership-correctness feedback"]
    G --> C
    F -->|Yes| H{"All six claimed owners<br/>match actual owners?"}
    H -->|Yes| I["Correct declaration<br/>Winning team = declaring team"]
    H -->|No| J["Incorrect declaration<br/>Winning team = opposing team"]
    D -->|60-second deadline| K["Incomplete or absent submission<br/>Winning team = opposing team"]
    D -->|Both teammates empty and a card missing| K
    I --> L(["Resolve locked set (Diagram 8)"])
    J --> L
    K --> L
```

## 8. Set Resolution and Score Update

```mermaid
flowchart TD
    A(["Declaration result: locked set and winning team"]) --> B{"Set still locked and unresolved,<br/>result belongs to current declaration?"}
    B -->|No| X(["Reject stale or duplicate resolution"])
    B -->|Yes| C["Stop assignment timer"]
    C --> D["Remove all six cards from actual owners"]
    D --> E["Mark exactly one resolved set"]
    E --> F["Place set in winning team's public area"]
    F --> G["Award exactly one point<br/>Record result and clear completed declaration"]
    G --> H{"Either team's score = 5?"}
    H -->|Yes| I(["Finish immediately (Diagram 16)"])
    H -->|No| J{"Current game was already<br/>in final declaration stage?"}
    J -->|Yes| K["Release resolved set lock"]
    K --> L(["Await next endgame set initiation"])
    J -->|No| M{"Either team now has zero total cards?"}
    M -->|Yes| N(["Enter final declaration stage"])
    M -->|No| O{"Active declarer<br/>still holds cards?"}
    O -->|Yes| P["Keep active player<br/>Fresh 30-second timer"]
    P --> Q(["Normal question turn"])
    O -->|No| R(["Eligible teammate selection (Diagram 9)"])
```

## 9. Active Player Loses Their Last Card

```mermaid
flowchart TD
    A(["Resolved declaration leaves active player empty"]) --> B{"Winner already exists?"}
    B -->|Yes| C(["Finish; no turn transfer"])
    B -->|No| D{"Either team has no cards?"}
    D -->|Yes| E(["Enter final declaration stage"])
    D -->|No| F["Outgoing active player selects<br/>a teammate holding at least one card<br/>30-second selection deadline"]
    F --> G{"Selection valid?"}
    G -->|No| H["Reject; await valid selection"]
    H --> F
    G -->|Yes| I["Selected teammate becomes active"]
    F -->|Deadline| RND["Select random eligible teammate<br/>Announce the choice as random"]
    RND --> I
    I --> J["Start fresh 30-second question timer"]
    J --> K(["Normal question turn"])
```

## 10. Question Timeout and Opponent Turn Voting

```mermaid
flowchart TD
    A(["Question expires or cancelled selection leaves zero time"]) --> B["End active player's turn<br/>No card moves or score changes"]
    B --> C["Voting team = opposing team"]
    C --> D["Eligible candidates = voters' teammates<br/>with at least one card, including themselves"]
    D --> E["Start round 1, 60 seconds<br/>All 3 team members may vote"]
    E --> F["Execute shared voting procedure<br/>Diagram 11"]
    F --> G["Select eligible player by majority<br/>or random fallback after 3 unresolved rounds"]
    G --> H["Close vote and make selected player active"]
    H --> I["Start fresh 30-second question timer"]
    I --> J(["Normal question turn"])
```

## 11. Shared Voting State Machine

```mermaid
stateDiagram-v2
    state "Round 1, 60 seconds" as R1
    state "Round 2, 60 seconds" as R2
    state "Round 3, 60 seconds" as R3
    state "Majority candidate selected" as Majority
    state "Random eligible fallback" as Fallback
    state "Vote resolved" as Resolved

    [*] --> R1
    R1 --> R1: Accept single valid vote or reject invalid input
    R1 --> Majority: Candidate reaches 2 valid votes
    R1 --> R2: Deadline, or third ballot with no majority / clear votes
    R2 --> R2: Accept single valid vote or reject invalid input
    R2 --> Majority: Candidate reaches 2 valid votes
    R2 --> R3: Deadline, or third ballot with no majority / clear votes
    R3 --> R3: Accept single valid vote or reject invalid input
    R3 --> Majority: Candidate reaches 2 valid votes
    R3 --> Fallback: Deadline, or third ballot with no majority
    Majority --> Resolved: Confirm eligible selected player
    Fallback --> Resolved: Random from actual eligible players
    Resolved --> [*]
```

## 12. Vote Submission, Round Expiration and Candidate Eligibility

```mermaid
flowchart TD
    A(["Voting round active"]) --> B{"Vote purpose"}
    B -->|Question timeout| C["Candidates: voting-team players<br/>with nonempty hands"]
    B -->|Endgame| D["Vote candidates: eligible volunteers<br/>Random fallback pool: actual eligible holders"]
    C --> E{"Next event"}
    D --> E
    E -->|Vote| F{"Correct team, current round,<br/>before deadline, one vote per voter,<br/>target eligible for this vote?"}
    F -->|No| G["Reject; no new vote and no timer reset"]
    G --> E
    F -->|Yes| H["Record vote"]
    H --> I{"Candidate has 2 valid votes?"}
    I -->|Yes| J["Resolve immediately by majority"]
    I -->|No| S{"All three ballots recorded?"}
    S -->|No| E
    S -->|Yes| L
    E -->|Eligible endgame volunteer| K["Apply private possession check<br/>See Diagram 14"]
    K --> E
    E -->|Round expires without majority| L{"Round number less than 3?"}
    L -->|Yes| M["Clear votes<br/>Increment round<br/>Start fresh 60-second deadline"]
    M --> E
    L -->|No| N["Randomly select from actual eligible pool<br/>Announce the choice as random<br/>Do not leak private pool or its size"]
    J --> O(["Deliver selected player to<br/>turn-transfer or endgame flow"])
    N --> O
```

## 13. Final Declaration Stage: Entry and Set Locking

```mermaid
flowchart TD
    A(["State check after accepted transfer or declaration"]) --> B{"Either team already<br/>has 5 points?"}
    B -->|Yes| X(["Finish immediately"])
    B -->|No| C{"One team has zero cards?"}
    C -->|No| Y(["Continue normal gameplay"])
    C -->|Yes| D["Identify remaining team and empty team<br/>Disable question requests and timers"]
    D --> E["Await next endgame set initiation<br/>30-second initiation deadline"]
    E --> F["Receive initiation: actor and set"]
    F --> G{"Actor on remaining team,<br/>set unresolved,<br/>actor holds a card in set,<br/>no set already locked?"}
    G -->|No| H["Reject privately<br/>Do not disclose hidden holders"]
    H --> E
    G -->|Yes| I["First accepted operation locks set<br/>Reject concurrent attempts for other sets"]
    E -->|Deadline| LOW["Lock lowest-numbered eligible unresolved set"]
    LOW --> J
    I --> J["Start 60-second round 1<br/>Collect volunteers and votes"]
    J --> K(["Endgame declarer selection (Diagram 14)"])
```

## 14. Endgame Volunteering, Private Eligibility and Assignment

```mermaid
flowchart TD
    A(["Endgame vote for one locked set"]) --> B{"Player volunteers?"}
    B -->|Yes| C{"Player is on remaining team<br/>and holds a card from locked set?"}
    C -->|No| D["Reject privately<br/>Do not publish eligibility result"]
    D --> E["Continue voting and accept valid volunteers"]
    C -->|Yes| F["Register volunteer<br/>Publish voluntary candidacy only<br/>Do not reveal specific cards"]
    F --> E
    B -->|No| E
    E --> G["Vote by shared procedure (Diagrams 11-12)<br/>Two votes select a volunteer"]
    G --> H{"Majority after at most 3 rounds?"}
    H -->|Yes| I["Select confirmed eligible volunteer"]
    H -->|No| J["Randomly select an actual eligible holder<br/>Even when no volunteers<br/>Announce the choice as random<br/>Do not publish other holders or the pool size"]
    I --> K["One authorized declarer for locked set"]
    J --> K
    K --> L["Skip 10-second selection stage<br/>Start 60-second assignment timer immediately"]
    L --> M["Run assignment validation and timeout<br/>Diagram 7"]
    M --> N{"Correct ownership assignments?"}
    N -->|Yes| O["Award set to remaining team"]
    N -->|No or timeout| P["Award set to empty team"]
    O --> Q["Remove six cards, award point<br/>Resolve locked set exactly once"]
    P --> Q
    Q --> R{"Either team reaches 5?"}
    R -->|Yes| S(["Finish immediately and reveal hands"])
    R -->|No| T["Release resolved set lock"]
    T --> U(["Await next eligible set initiation<br/>Diagram 13"])
```

## 15. Timer Lifecycle and Cancellation Accounting

```mermaid
stateDiagram-v2
    state "Question timer: 30s" as Question
    state "Set-selection timer: 10s" as Selection
    state "Resumed question timer" as Resumed
    state "Assignment timer: 60s" as Assignment
    state "Voting round: 60s" as Voting
    state "Teammate selection: 30s" as TeammateWait
    state "Endgame initiation: 30s" as EndIdleWait
    state "Game finished, all timers stopped" as Stopped

    [*] --> Question: Start game
    Question --> Question: Successful request, both teams have cards / reset same player
    Question --> Question: Failed request / reset target
    Question --> Selection: Suspend question / record R
    Selection --> Assignment: Valid selection before deadline / lock
    Selection --> Resumed: Expire / max(0, R minus elapsed selection) positive
    Selection --> Voting: Expire / remaining question time zero
    Resumed --> Question: Valid request, both teams retain cards / fresh timer as applicable
    Resumed --> Selection: New eligible attempt
    Resumed --> Voting: Question time expires
    Question --> Voting: Question time expires
    Question --> EndIdleWait: Successful request leaves a team empty
    Resumed --> EndIdleWait: Successful request leaves a team empty
    Assignment --> Question: Nonwinning set resolution / same player retains normal turn
    Assignment --> TeammateWait: Nonwinning set resolution / teammate choice required
    Assignment --> EndIdleWait: Nonwinning set resolution / endgame required
    Assignment --> Stopped: Set resolved / score reaches 5
    Voting --> Voting: No majority / new round on deadline or third ballot if below 3
    Voting --> Question: Timeout vote selects next player
    Voting --> Assignment: Endgame vote selects declarer of locked set
    TeammateWait --> Question: Eligible teammate selected or random timeout fallback
    EndIdleWait --> Voting: Endgame set locked and vote started, including timeout fallback
    Stopped --> [*]
```

## 16. Immediate Victory and Final Reveal

```mermaid
flowchart TD
    A(["Resolved set awards one point"]) --> B{"Either team's score equals 5?"}
    B -->|No| C(["Evaluate next gameplay stage"])
    B -->|Yes| D["Mark game finished<br/>Identify winning team"]
    D --> E["Stop and invalidate question,<br/>selection, assignment and voting timers"]
    E --> F["Reject further gameplay actions<br/>No new turn, vote or declaration"]
    F --> G["Reveal all six remaining player hands"]
    G --> H["Preserve final scores and awarded sets"]
    H --> I["Leave unresolved sets unplayed<br/>No extra points for remaining cards"]
    I --> J(["Terminal game state"])
```

## 17. Authoritative Action Acceptance and Atomic Transition

```mermaid
flowchart TD
    A(["Receive player action or scheduled deadline event"]) --> B{"Game already finished?"}
    B -->|Yes| X(["Reject or ignore; no state change"])
    B -->|No| C{"Current game state, phase, actor,<br/>set lock and timer/round identity match?"}
    C -->|No| X
    C -->|Yes| D{"Event already processed?"}
    D -->|Yes| X
    D -->|No| E{"Player action or timer event?"}
    E -->|Player action| F{"Before applicable deadline,<br/>payload and action valid?"}
    F -->|No| X
    F -->|Yes| G["Apply the relevant game transition"]
    E -->|Scheduled timeout| H{"Corresponding deadline reached<br/>and timer not replaced or cancelled?"}
    H -->|No| X
    H -->|Yes| G
    G --> L{"Score reaches 5?"}
    L -->|Yes| M["Include terminal state and timer invalidation"]
    L -->|No| N["Include next legal phase and timer transition"]
    M --> I["Check card conservation, set partition,<br/>scoring, eligibility and single phase"]
    N --> I
    I --> J{"Invariants hold?"}
    J -->|No| K(["Abort transition; preserve prior authoritative state"])
    J -->|Yes| O["Commit accepted result atomically exactly once"]
    O --> P["Publish only authorized state and current event"]
    P --> Q(["Await next action if game ongoing"])
```

## 18. Hidden Information and Legal Action Projection

```mermaid
flowchart TD
    A(["Authoritative game state"]) --> B{"Requested observation<br/>authorized participant?"}
    B -->|No| X(["Reject access"])
    B -->|Yes| C{"Game finished?"}
    C -->|Yes| D["Reveal all remaining hands<br/>Final scores and awarded sets"]
    D --> E(["Final participant observation"])
    C -->|No| F["Include own hand and public state:<br/>teams, seats, card counts, scores,<br/>awarded sets, active player and timer"]
    F --> G["Include current request or permitted<br/>declaration and vote status only"]
    G --> H["Include privately allowed actions,<br/>own selection options and own draft"]
    H --> I["Remove other hands, hidden ownership,<br/>old requests, old assignments,<br/>private candidate pool and seed"]
    I --> J["Generate legal requests without<br/>checking actual target ownership"]
    J --> K(["Authorized live observation<br/>Same rules for humans and AI"])
```

## 19. No-History Public Event Update

```mermaid
flowchart TD
    A(["Accepted game event"]) --> B{"Event type"}
    B -->|New card request resolution| C["Replace prior request with<br/>current requester, target, card, outcome"]
    B -->|Declaration selection opened| D["Publish permitted selection status and timer<br/>Keep private selectable sets hidden"]
    B -->|Set locked| E["Publish selected set and permitted status<br/>Keep incomplete assignments hidden"]
    B -->|Declaration resolved| F["Publish result and newly awarded set<br/>Do not retain old owner assignments publicly"]
    B -->|Vote or volunteering| G["Publish permitted voting state and<br/>voluntary candidates only"]
    B -->|Game finished| H["Reveal remaining hands"]
    C --> I["Return authorized observations"]
    D --> I
    E --> I
    F --> I
    G --> I
    H --> I
    I --> J["Private backend log may retain events<br/>No live history or replay access"]
```

## 20. Stale Action and Deadline Race Examples

```mermaid
flowchart TD
    A(["Two competing events arrive for a current phase"]) --> B{"Event ordering and current deadline"}
    B -->|Valid set selection accepted before deadline| C["Lock set, replace selection timer<br/>Start assignment timer"]
    C --> D["Later selection timeout is stale<br/>Ignore it"]
    B -->|Selection timeout wins| E["Cancel attempt and deduct elapsed time"]
    E --> F["Later set-selection action is stale<br/>Reject it"]
    B -->|Valid assignment accepted before deadline| G["Resolve set exactly once"]
    G --> H["Later assignment timeout is stale<br/>Ignore it"]
    B -->|Assignment timeout wins| I["Award set to opposing team exactly once"]
    I --> J["Later submission rejected"]
    B -->|Two endgame set initiations| K["First valid committed initiation locks set"]
    K --> L["Other initiation rejected while lock exists"]
    B -->|Two votes reach a majority simultaneously| M["First accepted resolution closes vote"]
    M --> N["Remaining vote events cannot select again"]
    D --> O["Single authoritative outcome"]
    F --> O
    H --> O
    J --> O
    L --> O
    N --> O
```
