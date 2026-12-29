# Literature — Model Training

This document has two parts with different status:

| Part                                                  | Status                                                                                          |
| ----------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| [Part 1: Data use](#part-1-data-use-in-training)      | Data-use decisions are approved. Model and training choices remain proposals. Dated 2026-12-26. |
| [Part 2: Draft design](#part-2-draft-training-design) | **AI-generated draft, not reviewed or approved.** Sections are numbered D1 to D18.              |

Training has not started. What the code does today is in [AI_IMPLEMENTATION.md](AI_IMPLEMENTATION.md) and [ml/README.md](../ml/README.md).

**Related:** [DATASET.md](DATASET.md), [DATA_GENERATOR.md](DATA_GENERATOR.md), [DATASET_EVALS.md](DATASET_EVALS.md), [AI.md](AI.md) (unapproved draft)

### Where the parts differ

Items marked **Approved** in Part 1 or in [DATASET.md](DATASET.md) take precedence over the draft. Apart from its section numbers, the draft text is unchanged, so these differences remain in it:

| Topic           | Part 1 and DATASET.md                                                            | Draft                                                                              |
| --------------- | -------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| Split unit      | `dealGroupId`                                                                    | Game or seed group (D6.4)                                                          |
| Data format     | Gzip-compressed JSONL. Parquet is **Deferred**                                   | JSONL and Parquet (D2)                                                             |
| Memory          | One TypeScript implementation. Training consumes the retained evidence it stored | Several new memory realizations of the same history for belief training (D6.5)     |
| Supervised rows | One row per policy decision                                                      | Rows for all relevant observed states, including nonacting seats, if useful (D6.3) |

## Part 1: Data use in training

The labels **Approved**, **Default**, **Proposed** and **Deferred** are defined in [DATASET.md](DATASET.md) section 1.

### 1. Objective

Train an agent that plays Literature competitively under imperfect information and configurable memory. Winning is the primary objective.

The model architecture belongs in AI.md, which is still an unapproved draft. This part covers how training uses data. It does not approve an architecture. The untrained model that exists in `ml/` is described in [AI_IMPLEMENTATION.md](AI_IMPLEMENTATION.md).

- Train a game-specific network from scratch. Do not fine-tune a general-purpose language model.
- Do not begin large-scale training until the dataset passes its release gates.
- Training intake consumes a sealed `literature-training-view/3` bundle. Actor inputs stay on the allowlist. Restricted provenance, seeds and hidden hands stay outside those inputs. After transfer, revalidate the portable bundle before training.

### 2. Stages

| Stage | Work                              | Data                                          | Status                                                                  |
| ----- | --------------------------------- | --------------------------------------------- | ----------------------------------------------------------------------- |
| 1     | Dataset generation                | [DATA_GENERATOR.md](DATA_GENERATOR.md)        | Implemented through Phase 6; production generation needs owner approval |
| 2     | Ownership pretraining             | Natural, non-privileged games                 | **Proposed**                                                            |
| 3     | Imitation of approved policies    | Approved policies' `ACT` decisions            | **Proposed**                                                            |
| 4     | Reinforcement learning with MAPPO | Fresh on-policy rollouts                      | **Deferred**                                                            |
| 5     | Tactical curriculum               | Targeted scenarios, as controlled experiments | **Deferred**                                                            |

Offline data cannot stand in for on-policy rollouts. Actions recorded from another policy have the wrong probabilities for PPO updates.

### 3. Reading data

**Approved.**

- Load actor features only through the allowlisted loader in [DATASET.md](DATASET.md) section 5.
- A Python loader must pass the same fixtures as the TypeScript reference loader.
- Keep targets in a separate object that the actor's forward pass cannot receive.
- A centralized critic may read restricted tables through its own loader. It must share no feature-building code path that could route hidden data to the actor.
- Do not reimplement the engine, public projection or memory in Python.

### 4. Data selection

#### 4.1 Ownership prediction

**Approved.** Start from natural games with authorized policies only: random, heuristic and mixed-strength rosters.

- Compute loss only where `unknownMask` is true. Report accuracy on unknown cards separately, so known cards do not inflate it.
- Truncated games are included, because their pre-action labels are valid.
- Long games supply more decisions. Weight or cap decisions per game, and report which was used.
- What players do is evidence about what they hold, so a model learns the habits of the policies in its data. Report results by policy type and on held-out policies.

Targeted data may be added later if a separate evaluation shows that calibration on natural held-out games does not worsen. It is not permanently excluded.

#### 4.2 Imitation

**Approved.** Use decisions only when all of these hold:

- The policy is on an approved list, with recorded strength against fixed baselines.
- `informationRegime` is `authorized`.
- `disposition` is `ACT`. `WAIT` is excluded initially and kept for later work.

Random actions and privileged scripted actions are never expert demonstrations. Forced decisions with one legal action are excluded from default imitation and kept for ownership and value use. Imitation training reads only the stored training split. Validation is used only for validation. Test records stay unused until a held-out evaluation.

An action chosen with full memory is not a demonstration for a low-memory agent. Pair each action only with the retained evidence that produced it.

#### 4.3 Value estimation

- Values describe the policies that generated the data, not optimal play. Record which policies they represent.
- Use outcome targets only from finished games.
- Dropping truncated games removes long, cautious play from the sample and can bias values. Report the truncated share by policy type beside every value result.

#### 4.4 Tactical data

- Targeted scenarios, authored deals and branches support curricula and controlled experiments.
- Keep `actual_state` rollout results out of training targets for decisions. They reflect cards the player could not see.
- The tactical holdout is never used for training, tuning or threshold selection.
- The training loader refuses `tactical_holdout` and never joins `literature-tactical/1` rows into actor inputs.
- Experimental, unsupported, inconclusive and `actual_state` tactical rows are not policy targets.

### 5. Memory and difficulty

**Approved.** One TypeScript memory implementation produces retained evidence, and training consumes it. Phase 4 stores those snapshots in `literature-dataset/2`. The generator is `0.6.0`, memory `symbolic-v1.1` and belief provider `symbolic/1.1`. A versioned adapter reconstructs `literature-training-view/3` from those tables. Training consumes those ego-relative actor inputs. Python schema version 1 is retired. Silent conversion to version 1 is refused. Python does not reimplement projection or memory.

- V1 uses symbolic beliefs to bootstrap generation. V2 will use neural beliefs, as AI.md intends. V1 does not limit the final design.
- Record the memory configuration and provider version for every dataset and checkpoint.
- Moving to V2 changes what is forgotten. Retrain and re-evaluate. Do not mix V1 and V2 behaviour under one difficulty label.
- For reinforcement learning, reuse the exact retained evidence from the rollout when computing PPO ratios. Never resample forgetting.
- Difficulty 100 keeps all authorized evidence. It does not reveal hidden cards or imply perfect play.
- Difficulty is a setting. Playing strength is measured separately.
- Victories against `random-legal` are not evidence of optimal or human-level play.
- Lower-rating truncation and difficulty-strength calibration remain outstanding. They must be resolved or explicitly qualified before production mixed-difficulty generation.

### 6. Rewards

**Approved:** rewards are configuration, computed at training time from raw score events and the termination record. The dataset stores none.

Starting candidate, subject to AI.md (**Default**):

| Event                       | Reward |
| --------------------------- | -----: |
| Team wins                   |   +100 |
| Team loses                  |   -100 |
| Team is awarded a set       |     +5 |
| Opponents are awarded a set |     -5 |

- Compare terminal-only, terminal plus set, and bounded shaping.
- Do not add an unconditional penalty for incorrect declarations. The set award already carries the cost, and a sacrifice may be sound.
- Do not reward collecting cards or declaring for its own sake.
- A truncated game has no terminal reward. It is not a loss, a draw or zero. Mark its return as censored, then exclude it or bootstrap from a value estimate, and report which.
- Hash the reward configuration into the experiment record.

### 7. Self-play

**Deferred.** The intended order is: initialize the shared policy, play baselines, add self-play, keep a pool of past checkpoints, vary teammates and opponents, collect fresh rollouts, update, and evaluate against held-out opponents.

All six seats may share weights but need independent observations and memory. During play the actor runs without the critic or any hidden state.

### 8. Evaluation

Report with game-level confidence intervals, paired deals and rotated seats:

- Win rate and set difference against fixed baselines and held-out policies.
- Ownership log loss, Brier score and calibration on unknown cards.
- Request success and declaration accuracy.
- Tactical results, split by positive, negative and ambiguous cases.
- Results by difficulty, with retention and strength reported separately.
- Illegal action rate and inference latency.

Evaluate tactics by outcome estimates. Do not count a sacrifice as a success because it happened, or an action as correct because it worked in one hidden state.

### 9. Experiment records

Record the dataset release and checksum, engine commit, ruleset fields, memory and provider versions, selection filters, reward configuration, hyperparameters, seeds, results and checkpoint IDs.

Runs are logged locally and, optionally, in Weights & Biases; see [OBSERVABILITY.md](../ml/OBSERVABILITY.md). Checkpoints use PyTorch during development. ONNX export is **Deferred** until numerical equivalence is checked.

### 10. Risks to training correctness

| Risk                                                                   | Control                                                     |
| ---------------------------------------------------------------------- | ----------------------------------------------------------- |
| Belief model learns the heuristic's habits instead of general evidence | Several policies, held-out policies, results by policy type |
| Targeted data distorts ownership odds                                  | Natural data first, with a calibration test before mixing   |
| Truncation hides cautious play                                         | Limits and reporting by policy type and scenario            |
| Hindsight enters decision labels                                       | `information_set` estimates only                            |
| V1 forgetting becomes a permanent assumption                           | Versioned provider, full history retained                   |
| A tidy loader still leaks                                              | Allowlist, planted-leak tests, hidden-card swap tests       |
| Low-strength imitation limits the model                                | Strength threshold for approved policies                    |
| Unnatural timing                                                       | Remaining time treated as a weak feature; test without it   |

### 11. Open decisions

- Strength threshold for the approved imitation list.
- Decision weighting for long games.
- Where the V2 provider runs during rollouts, since the memory store is in TypeScript and training is in Python.
- All model choices listed in AI.md section 20.

## Part 2: Draft training design

> **AI-GENERATED DRAFT: NOT REVIEWED OR APPROVED**
>
> This part is a proposed training specification. Numerical budgets, hyperparameters, reward coefficients, curriculum frequencies and promotion thresholds require experimental validation. It does not modify the game rules or approve additional model components. Full belief reconstruction is the previously approved design decision.

**Version:** 0.1 (draft)  
**Ruleset:** `literature-6p-v1.1` (pin the actual engine ruleset and commit for each run)  
**Dependencies:** [AI.md](AI.md), [RULES.md](RULES.md), [GAME_ENGINE.md](GAME_ENGINE.md), [GAME_FLOWS.md](GAME_FLOWS.md)  
**Scope:** Offline model training, synthetic data, environment adaptation, rewards, experiments, model selection and reproducibility.  
**Out of scope:** Frontend, authentication, Convex game operations, production serving architecture, account ratings, and implementation of new game rules.

### D1. Training objective and non-negotiable constraints

The primary objective is to maximize the probability that the AI player's team wins a complete match under the approved rules. Individual card acquisition, correct declarations and information gain are useful only insofar as they support this objective.

Train a small memory-augmented, neuro-symbolic encoder-only Transformer actor-critic from random initialization. The Transformer and actor share representations; the ownership belief head is the only initial auxiliary learned prediction head. The critic is centralized during training and is never used as a source of privileged information for the live actor.

Do not train or fine-tune a language model for the primary policy. Do not require dedicated neural networks for threat, opportunity, intent, or turn value. Those behaviors are represented by lightweight strategic features, rewarded through team outcomes and evaluated experimentally.

Requirements:

- Use the authoritative TypeScript game engine for every simulation transition and legal action.
- All seats use only their own authorized observations and retained memories for actions.
- Permit full protected state only for critic training, supervised ownership targets, simulator validation, and authorized offline analysis.
- Preserve difficulty-controlled selective forgetting, including complete authorized memory at rating 100.
- Reconstruct all beliefs and derived strategic features after relevant observations, following the approved full reconstruction algorithm in AI.md.
- Never treat a model-generated transcript, a fabricated game result, or an imagined hidden arrangement as a real engine trajectory.
- Separate deterministic legality and logical deduction from learned strategic decisions.
- Keep rare tactics as curriculum and evaluation scenarios, not mandatory action rules.
- Do not optimize secondary reward, ownership accuracy, or request success at the expense of actual held-out win rate.

### D2. Training system

```mermaid
flowchart TD
    GE["Authoritative TypeScript engine"] --> SIM["Headless Node simulator"]
    SIM <--> ENV["PettingZoo AEC adapter"]
    SIM --> RAW["Immutable synthetic match traces"]
    RAW --> DATA["Seat-specific observations + protected labels"]
    DATA --> SPLIT["Deal-group train / validation / test separation"]
    SPLIT --> PRE["Supervised ownership pretraining"]
    SPLIT --> BC["Optional heuristic behavior cloning"]
    PRE --> ACT["Initialize shared actor and belief head"]
    BC --> ACT
    ACT --> RL["MAPPO with frozen behavior snapshots"]
    ENV <--> RL
    RL --> CK["Versioned model checkpoints"]
    CK --> BENCH["Held-out tournaments and tactical evals"]
    BENCH --> PROM{"Promotion gates satisfied?"}
    PROM -->|No| RL
    PROM -->|Yes| CAL["Difficulty calibration"]
    CAL --> FINAL["Frozen actor and reproducible training report"]
```

| Layer             | Technology                              | Requirement                                                           |
| ----------------- | --------------------------------------- | --------------------------------------------------------------------- |
| Rules             | Existing TypeScript engine              | No duplicate Python rules implementation                              |
| Simulator         | Node.js persistent process              | In-process, headless, logical clock                                   |
| Python bridge     | Versioned structured local messages     | Reset, observe, step, clock-advance; no production network per action |
| Environment       | PettingZoo AEC                          | Sequential accepted actions and separate trusted system transitions   |
| Learning          | PyTorch                                 | Supervised learning, MLP/PPO baseline and MAPPO                       |
| Memory / features | Versioned deterministic and seeded code | Identical semantics in data generation and training                   |
| Data              | JSONL, Parquet, manifests               | Raw trace reproducibility and protected label separation              |
| Tracking          | Weights & Biases or local offline logs  | Optional external service; never required for correctness             |
| Testing           | Pytest and existing engine Vitest/evals | Deterministic smoke tests and budgeted experiment suites              |

Use the existing workspace conventions and package manager. Do not provision cloud compute or introduce distributed training in the first implementation.

### D3. Training stages and strict exit gates

| Stage | Deliverable                           | Exit gate                                                                                                    |
| ----- | ------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| T0    | Engine-backed simulation adapter      | Seeded replay parity, all phases represented, zero identity/card leaks in required tests                     |
| T1    | Random legal and heuristic agents     | Reproducible complete games; truncations separately classified; phase-specific legal action coverage         |
| T2    | Memory and reconstruction pipeline    | Retention reproducible; difficulty 100 retains all authorized events; forgotten evidence cannot be recovered |
| T3    | Versioned supervised dataset          | No game/seed-group leakage across splits; ownership labels correctly aligned with decisions                  |
| T4    | Ownership belief pretraining          | Lower held-out unknown-card NLL than uniform feasible-owner baseline; calibration and constraint tests pass  |
| T5    | MLP actor-critic smoke and baseline   | PPO ratio parity, reward bookkeeping, terminal/truncation and checkpoint tests pass                          |
| T6    | Small Transformer MAPPO pilot         | Finite losses, no hidden inputs, measurable learning against frozen baselines                                |
| T7    | Population training and curriculum    | Improved held-out win rate and risk/coordination benchmarks without unacceptable regressions                 |
| T8    | Difficulty calibration and final test | Calibrated difficulty ordering, retained-memory tests and locked evaluation report                           |
| T9    | Optional model refinements            | Add a learned head, search or optimization only to address a measured deficiency                             |

Do not advance because a test count, epoch count, or training reward increases. Advance after the relevant correctness and generalization gates. Numeric model-quality thresholds must be preregistered before their evaluation, not chosen retrospectively from successful runs.

### D4. Simulator and multi-agent training environment

#### D4.1 Environment contract

Each environment contains exactly six seats with two teams of three. The bridge provides a validated reset and step interface around the existing engine.

| Operation          | Requirement                                                                                |
| ------------------ | ------------------------------------------------------------------------------------------ |
| reset              | Seeded initial deal, randomized eligible starting seat, configured roster and ratings      |
| observe(seat)      | Authorized player observation and phase-specific legal options                             |
| step(seat, action) | Validate through the engine, advance state only on an accepted command                     |
| clock advance      | Use logical times for approved timer transitions; never sleep through a 30/60-second phase |
| system transition  | Trusted engine-owned expiry, fallback and phase transitions, not an actor action           |
| terminal           | Actual engine outcome at five points                                                       |
| truncation         | Simulator cap, cancellation or other resource boundary, not a loss or tie                  |

The simulator shall emit authorized observations to nonacting seats as relevant public events occur, including empty-handed seats. Process votes, volunteering and endgame choices through legal engine transitions. Deterministic ordering resolves simulated simultaneous participation, without exposing private ballots or eligibility. Never invent recovery from an untimed or exceptional phase; apply the current engine contract.

Check seed parity, invariants, observation isolation and deadline behavior before any large run. Malformed bridge messages, rejected advertised legal actions, and incorrect transitions are infrastructure errors, not negative reinforcement examples.

#### D4.2 Clock and step semantics

Define one environment time index as an accepted engine transition, including trusted system transitions. Observation polling, inference retries, rejected commands and duplicate delivery are not reward-bearing transitions.

Use the same transition timeline for all six seats. Each seat may act at a different frequency; team reward still belongs to each teammate. Keep per-seat action trajectories and the global reward timeline. Empty-handed seats with no future action must still receive the terminal outcome in training returns for their prior actions.

A policy sample exists only when an eligible seat selects an actual legal command. There is no policy log probability for engine-controlled expiry or fallback.

#### D4.3 Parallel execution

Start with one environment and deterministic CPU execution. Then profile 2, 4, 8 and at most 32 environments as initial candidates. Use persistent Node workers/batched inference instead of launching a new process for every move.

Each environment and seat has independent state, game randomness and memory RNG. Batch only observations that are legitimately available. Scheduling, parallel count and worker restarts must not accidentally alter seeds, event order or retained evidence.

### D5. Agents and baseline population

| Agent                               | Purpose                                                                         |
| ----------------------------------- | ------------------------------------------------------------------------------- |
| Random legal                        | Smoke testing, weakest benchmark, environment exploration                       |
| Symbolic heuristic                  | Uses authorized deductions and current hand to choose requests and declarations |
| Risk-aware heuristic                | Adds deterministic threat, set progress and teammate opportunity features       |
| Aggressive / conservative heuristic | Strategic opponent diversity and assumption testing                             |
| Forgetful heuristic                 | Difficulty-conditioned memory restrictions on the same legal interface          |
| MLP actor-critic                    | Fast learned reference using reconstructed features                             |
| Transformer actor-critic            | Target shared policy                                                            |
| Frozen checkpoint                   | Population self-play, league and regression opponent                            |

The heuristic is a baseline, not an oracle. It must never receive actual hidden hands. Build the simplest correct rules-based agent first, and record its win rates against weaker and diverse fixed opponents before neural training.

Optional LLM demonstration experiments are explicitly outside the minimum training path. If ever evaluated, each LLM agent receives only authorized observations, proposes one legal action and uses the same authoritative simulator. Do not fabricate games from text.

### D6. Data generation and datasets

#### D6.1 Four distinct data products

| Dataset                  | Contents                                                                                                             | Use                       |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------- | ------------------------- |
| Raw synthetic games      | Engine events, commands, logical clock, seeds, outcomes and protected state snapshots or reconstructible references  | Replay and audit          |
| Supervised ownership     | Retained authorized observations paired with true current owners and masks                                           | Belief pretraining        |
| Demonstrations           | Legal actions from vetted heuristic agents with decision-time inputs                                                 | Optional behavior cloning |
| On-policy MAPPO rollouts | Actual policy actions, exact behavior log probabilities, frozen input realizations, critic values, rewards and flags | Reinforcement learning    |

Do not use an arbitrary offline action history as an on-policy PPO batch. Old policies and heuristics supply environment experience or explicitly labeled offline demonstrations, not current-policy importance ratios.

#### D6.2 Synthetic match composition

Generate matches through a seeded mix of random, heuristic and personality agents. Rotate seats, teams, start players and difficulty ratings. Reuse compatible deals for paired evaluations; randomize training games independently.

Use the existing engine eval fixtures for phase, timer and rare-event seeds where appropriate. Deliberately include difficult examples without replacing natural-distribution games with constructed states. A scenario is either a verified reachable replay state or an explicitly marked invariant-valid constructed state. Keep the latter separate in evaluation.

Collect the following per match:

- Game ID, seed group, exact engine commit/ruleset and simulator version.
- Initial roster, seat mapping, policy/checkpoint IDs, per-seat difficulty and memory config.
- Shuffle entropy and independent memory RNG streams required for reproduction.
- Accepted action/system transition sequence and logical clock.
- Per-seat authorized observations at each exposure event.
- Terminal outcome or truncation reason.
- Protected ownership truth sufficient to create supervised labels.

#### D6.3 Supervised row contract

```text
Actor-visible inputs:
  game_id, observation_index, phase, seat-relative identity
  current authorized hand, public counts, scores, resolved-set mask
  current public/authorized event and legal candidates
  difficulty, retained_event_sequence, valid_event_mask
  sound symbolic constraints, relational features
  versioned derived feature inputs and unknown/unavailable masks

Protected targets (never actor inputs):
  owner_by_card[54], unresolved_mask[54], unknown_owner_mask[54]
  optional critic state and actual return
```

Rows correspond to a specific pre-action or authorized observation state. The owner label is the true owner **at that state**, never the final revealed owner or future owner. Resolved cards have no active owner and are excluded. Label ordering matches canonical card IDs and seat-relative mappings.

Create rows for all relevant observed states if useful for ownership learning, including nonacting seats. Limit overrepresentation of long games and high-frequency request states using explicit sampling or per-game weights. Report both per-card and per-game metrics.

#### D6.4 Data partition

Use a seeded game/seed-group split: suggested initial train/validation/test proportions 80/10/10. Deduplicate game hashes and scenario families across partitions. Mirrored deals, alternate memory variants, seat rotations of equivalent games, and derived rows from one trajectory stay in the same split.

Validation guides model/checkpoint and hyperparameter selection. The locked test is used after selection only; if it becomes a development benchmark, create a fresh locked split. Hold out opponent policy families and tactical scenario families where practical.

For on-policy RL, generate new training rollouts using training-only seed namespaces. Held-out tournament seeds and protected evaluation fixtures never enter imitation, curriculum generation, reward adjustment or replay buffers.

#### D6.5 Difficulty-conditioned augmentation

For supervised belief training, reconstruct multiple independently seeded memory realizations of the same legitimate history. Cover the full rating range with stratified samples including rating 100. Do not feed a forgotten event through a derived feature, constraint cache or hidden representation.

For RL, each rating must play its own actual on-policy game. Replay of an expert's action under a weaker memory configuration is not a valid on-policy sample, even if its legal action happens to be unchanged.

### D7. Memory and belief reconstruction during training

Follow AI.md's approved full reconstruction design; do not build a more powerful training-only actor memory.

```mermaid
flowchart TD
    A["Relevant authorized observation"] --> D["Deduplicate, update seat memory"]
    D --> B["Reconstruct preliminary constraints and beliefs"]
    B --> I["Compute memory importance"]
    I --> F["Apply one seeded forgetting/capacity pass"]
    F --> E{"Evidence changed?"}
    E -->|Yes| R["Reconstruct final constraints, beliefs and features"]
    E -->|No| R2["Reuse within-event result"]
    R --> P["Eligible action selection"]
    R2 --> P
    P --> S["Save exact decision-time inputs and masks"]
```

Memory behavior is part of the observation process, not part of the actor's hidden weights. Stochastic forgetting is applied exactly once at each relevant event; retries do not repeat forgetting. Never use true ownership to decide memory importance.

At rating 100, retain all authorized observations. No silent sequence clipping, even in training. Use variable-length padding masks and length bucketing; split oversized batches or reduce batch size if necessary. Profile full reconstruction before adding any caching.

Deterministic relations: same card, same set, observed transfer chain, consecutive same-turn requests, repeated player pair and inactivity. Compute reinforcement from surviving evidence. Confirmed or high-confidence joint opponent-team ownership may increase eviction only under the approved experimental configuration. Unknown joint confidence must not be treated as certainty. Start with saturation disabled until the ordinary memory pipeline passes.

Joint estimates used by strategic features must be based on feasible authorized evidence and public counts. Start with sound proofs/bounds and bounded sampling with an explicit unavailable mask. Compare estimated confidence against true labels offline; never use true labels to fill missing actor inputs.

### D8. Supervised ownership training

#### D8.1 Model and targets

Target encoder-only Transformer: 2 layers, width 128, 4 attention heads, FFN width 256, 64-dimensional event embeddings projected to width 128, and 54 card query tokens. The ownership head produces six logits per card. Target total model size is approximately under one million parameters initially; measure actor and critic separately.

Baseline: uniform probabilities over feasible owners subject to observable constraints. Additional comparison: simple heuristic or constrained allocation. MLP, GRU and LSTM variants use the same memory and information boundary.

Apply hard ownership constraints only when logically justified from available information. A historical request must not establish current ownership through forgotten transfers. Current own hand, resolved sets and public counts take precedence.

#### D8.2 Loss

For unknown unresolved cards, train masked categorical cross-entropy:

```text
L_belief = -sum(mask[c] * log P(true_owner[c] | I))
           / max(1, sum(mask))
```

Exclude resolved cards and report known/forced ownership separately. If a sound constraint masks out the actual owner in a protected validation record, fail the deduction/label test; do not silently remove the sample or weaken a constraint merely to avoid a loss.

Initial optimizer candidates:

| Parameter         | Initial candidate                              |
| ----------------- | ---------------------------------------------- |
| Optimizer         | Adam or AdamW; choose one and record           |
| Learning rate     | 3e-4                                           |
| Batch size        | 64 sequences, reduce for long histories        |
| Weight decay      | 0 or 1e-4 comparison                           |
| Gradient clipping | 0.5 norm                                       |
| Epochs            | Up to 30 pilot epochs                          |
| Early stopping    | Validation unknown-card NLL, patience 5 epochs |

Track NLL, Brier score, unknown-card accuracy, accuracy by age and rating, and calibration error. Parameter count and inference latency are measured, not assumed. If calibration needs temperature scaling, fit only on validation data and save its version with the model.

#### D8.3 Strategic features

Derive lightweight player-set strategic features from reconstructed beliefs and retained observations rather than train dedicated threat, intent or opportunity networks. Initial tensor: [6, 9, 12] plus availability masks. Include estimated collection progress, same-set possession probability, near-completion probability, expected team/opponent cards, request activity, chain continuation, inactivity, uncertainty, acquisition potential, team completion and declaration feasibility.

Threat grows with collection progress and opponent match-point pressure; teammate opportunity depends on legal acquisition potential, likely ownership, estimated knowledge and continuation. These are candidate features, not fixed rules or supervised labels. Derived scores used for debugging need not be actor outputs.

Avoid confusing predicted future teammate knowledge with privileged access to another player's memory. Never assume a teammate recognizes a fact the current AI remembers.

### D9. Optional behavior cloning

Behavior cloning may initialize the actor using vetted heuristic decisions, but is not mandatory.

```text
L_BC = -mean(log pi_theta(a_expert | I, legal_mask))
```

Use only actions legal under the recorded actor input and conditions. A heuristic demonstration must not be selected using secret ownership or hindsight. Match the difficulty realization with the information originally available to the demonstrator. Compare cloning against random actor initialization with the same supervised belief pretraining and downstream RL budget.

Fail the stage if the demonstrator is substantially weaker than a simple baseline or leaks information. Do not assume a demonstration is optimal.

### D10. Reward specification

#### D10.1 Reference training reward

Use a dominant shared terminal team reward, with optional smaller intermediate rewards. The initial dense candidate is:

| Event                                         |                Reward per seat on relevant team |
| --------------------------------------------- | ----------------------------------------------: |
| Team wins                                     |                                            +100 |
| Team loses                                    |                                            -100 |
| Set awarded to own team                       |                                              +5 |
| Set awarded to opposing team                  |                                              -5 |
| Ordinary request, declaration, vote, transfer |                                 0 direct reward |
| Incorrect declaration                         |                   No separate automatic penalty |
| Individual shaping                            | Initially disabled; optional bounded experiment |

The +5/-5 set reward follows **the actual awarded team**, not the player who initiated the declaration. All three teammates receive the same team reward, including empty-handed seats. A terminal set contributes its set reward and its terminal reward once on the same transition.

Example: A1 sacrifices a set, A2 claims two later sets and team A eventually wins. The shared intermediate sequence is -5, +5, +5, then +100 at the terminal transition (plus any actual terminal set reward once). Credit earlier actions through returns, not a hardcoded bonus for sacrificing.

A maximum of nine awarded sets gives an absolute scalar set-reward accumulation bound of 45 per seat per match. If individual shaping is later enabled, set a conservative per-seat absolute accumulated budget (proposed pilot 5) and account for it in reports. Do not reward every successful request or card count. Never attach an extra penalty to all incorrect declarations because strategically sacrificing a set can be rational.

#### D10.2 Reward experiments

| Variant | Definition                                             |
| ------- | ------------------------------------------------------ |
| R0      | Terminal-only +100/-100                                |
| R1      | R0 plus shared set awards (+5/-5)                      |
| R2      | R1 plus explicitly bounded, optional strategic shaping |

Use R0 as an objective reference and R1 as the initial dense candidate. R2 is deferred until R0/R1 behavior is measured. Consider a potential-based term using the same discount and timebase:

```text
F_t = gamma * Phi(s_next) - Phi(s_current)
```

Derive potentials only from features permitted by the proposed experiment and define terminal potential consistently. Arbitrary clipping, finite budgets or partially observed approximations may break theoretical policy invariance; test rather than assume shaping is harmless. Report win rate separately from training reward. A training agent should not learn to prolong games, farm repeated requests, hoard cards or avoid valid sacrifices.

Set reward is not a substitute for winning. Prefer gamma = 1 as the episodic objective reference. Test gamma = 0.99 only as an alternative and report discount-induced changes to risk and timing. If normalizing rewards, apply one fixed scale to all components (for example divide by 100) and log both raw and scaled returns.

### D11. MAPPO training

#### D11.1 Centralized training, decentralized execution

```mermaid
flowchart LR
    O["Seat authorized input"] --> A["Shared actor"]
    A --> X["Sample legal action"]
    X --> E["Engine environment"]
    S["Protected global state"] --> C["Centralized critic"]
    E --> R["Rewards and transitions"]
    R --> G["Returns and advantages"]
    C --> G
    G --> P["PPO policy update"]
    G --> V["Value regression"]
    P --> A
    V --> C
```

The actor is shared between seats with ego-relative encodings and difficulty input. The critic receives centralized state, acting seat/team identity, phase, relevant public/private training state and permitted difficulty metadata. No gradient path or tokenizer may feed privileged critic features into actor input. Ownership labels are targets only.

Start with a small centralized MLP critic of width 128. Increase only when critic diagnostics and held-out policy performance justify it. Separate actor and critic parameters to enforce input isolation. The critic estimates the relevant seat/team return; it is not a target for a persistent actor-side threat model.

#### D11.2 Decision samples

Save for each actual current-policy decision:

- Policy version, seat/team, game ID, decision and transition indices.
- Exact authorized input and retained memory realization, with event ordering and sequence masks.
- Reconstructed constraints, joint estimate samples or deterministic feature values and corresponding availability masks.
- Exact candidate action list/order, action mask, chosen action/index and old masked log probability.
- Protected critic input, value estimate, subsequent rewards and next-decision value reference.
- Difficulty configuration, feature schema version, memory RNG/version and state transition flags.
- Terminal result or truncation reason.

Do not resample forgetting or joint ownership samples inside PPO optimization. At an unchanged checkpoint, recomputed masked log probabilities must match saved values within a documented tolerance. Reordering candidates, changing padding semantics, updating memory or modifying derived inputs after rollout collection invalidates the comparison.

Start with a frozen pretrained belief encoder/feature pipeline in the first PPO integration milestone to simplify verification. Train the actor on stored deterministic derived inputs. Later, optionally unfreeze the Transformer and belief head, version the entire behavior policy, and recompute trainable representations from the same stored raw input while keeping stochastic inputs fixed. Verify exact old-policy equivalence and document whether derived features use a frozen belief transform or are recomputed as part of the updated policy. Do not accidentally mix current beliefs into old log probabilities.

#### D11.3 Return construction with asynchronous decisions

For each seat, associate rewards occurring between its decision at transition t and its next decision at u with the prior action.

```text
k = u - t
R_gap = sum_{j=0}^{k-1} gamma^j * r[t+j]
delta = R_gap + gamma^k * V_next * continuation_mask - V_current
```

If there is no subsequent decision, accumulate all remaining team rewards through the real terminal or valid truncation, including the reward for winning while empty-handed. Do not manufacture dummy actions for inactive seats. For terminal use V_next = 0. Valid time-limit truncations may bootstrap from an explicitly recorded critic state/value and cut off the trace; infrastructure failures or unrecoverable invalid trajectories are excluded, with counts reported.

With gamma = 1, accumulated reward simplifies to the sum over intervening accepted engine transitions. Apply GAE using a documented decision-gap discount/trace convention (initial candidate (gamma * lambda)^k between this seat's decision samples). Keep continuation and trace-cut masks distinct at truncation and rollout boundaries. For a batch boundary with ongoing games, record the required bootstrap state and resolve pending gaps before updating, not by silently dropping intermediate rewards.

Test with small hand-derived reward traces: same-turn consecutive requests, failed request and control transfer, voting, timer expiry, empty-handed player, terminal-winning award, and truncation.

#### D11.4 Loss and optimization

```text
ratio = exp(log_pi_new - log_pi_old)
L_policy = -mean(min(ratio * advantage,
                     clip(ratio, 1-eps, 1+eps) * advantage))

L_value = mean((V_current - return_target)^2)
L_total = L_policy + c_v * L_value - c_ent * H_masked
          + c_belief * L_belief
```

Entropy is computed only over legal actions; forced actions with one candidate contribute no meaningful policy-choice gradient. Keep them for environment progression and value learning. Normalize advantages over valid current-policy decision samples; mask padding. Compute value targets from protected critic states. Log policy loss, value loss, entropy, KL approximation, clip fraction, advantage/return statistics and gradient norms.

Initial candidates:

| Hyperparameter               | Value                                                 |
| ---------------------------- | ----------------------------------------------------- |
| Policy learning rate         | 3e-4                                                  |
| Critic learning rate         | 3e-4                                                  |
| Gamma                        | 1.0 reference; compare 0.99                           |
| GAE lambda                   | 0.95                                                  |
| PPO clip epsilon             | 0.2                                                   |
| Value loss coefficient       | 0.5                                                   |
| Entropy coefficient          | 0.01                                                  |
| Belief auxiliary coefficient | 0 when frozen; 0.1 initial joint-learning experiment  |
| Gradient norm clip           | 0.5                                                   |
| PPO epochs per batch         | 4                                                     |
| Decision samples per update  | Start 2,048; scale to 8,192 only after profiling      |
| Minibatch size               | 128 or 256 decisions, adjust to sequence memory       |
| Target approximate KL        | 0.02 optional early stop; tune against stability      |
| Policy population            | Begin with current policy + fixed heuristic opponents |

Use a CPU smoke run; check every loss is finite. Do not promote a checkpoint merely because losses decrease. Save optimizer, checkpoint, training step, RNG state, environment manifests and configuration. Freeze the behavior snapshot during collection and update it only at rollout boundaries.

### D12. Self-play, opponent population and memory ratings

#### D12.1 Population training

Begin with all-current-policy games and matches against frozen random/heuristic baselines. Include rotated teams. Once learning is stable, mix older checkpoints and diverse fixed policies to reduce forgetting and exploitability. Do not include frozen opponent actions in the current actor's PPO update.

Initial rollout mixture candidate (profile and adjust):

| Match type                                                   | Starting fraction |
| ------------------------------------------------------------ | ----------------: |
| Current policy self-play                                     |               50% |
| Current policy against frozen heuristic/checkpoint opponents |               35% |
| Mixed-policy and mixed-difficulty teammates                  |               10% |
| Tactical curriculum scenarios                                |                5% |

This is a sampling proposal, not a guarantee of sufficient learning. Keep the selected mixture fixed for a comparison; report actual counts, win/loss and truncation by category. Adjust frequency only between versioned experimental runs. Identical teams playing themselves are not an independent indication of strength.

#### D12.2 Difficulty-conditioned policy

Use one shared set of weights with rating input. Sample from rating bands 0-25, 26-50, 51-75, 76-99, and 100. Start with approximately balanced bands and include heterogeneous teammates and opponents.

Train with the actual per-seat retention realization. A 100-rated agent retains every legitimately exposed event, not every secret engine event. Difficulty 100 does not entail optimal or undefeated play.

Calibrate memory parameters independently of policy strength. Compare memory-only restrictions before enabling extra sampling noise or compute budgets. Do not assume win rate is linear in rating.

### D13. Targeted tactical curriculum

Train sophisticated and cooperative behavior through examples and team outcomes, not a separate network or unconditional override.

| Family                      | Positive cases                                                          | Negative / contrast cases                                                                       |
| --------------------------- | ----------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| Progressive opponent threat | Targeting a collector is justified by strong ownership evidence         | Uncertain request gifts a dangerous player the turn; safer alternative exists                   |
| Opponent match point        | Prevent giving opponent a decisive scoring run                          | High probability successful request is still worthwhile if it prevents a threat                 |
| Teammate opportunity        | Teammate holds missing cards and can acquire one or more sets           | Teammate lacks eligible card, has weak memory or cannot continue after a declaration            |
| Forced winning sacrifice    | Score 4-3; legal sacrifice leaves teammate with proven final-set access | Sacrifice gives opponent fifth point, or opponent holds all final-set cards                     |
| Multi-set sacrifice         | Giving up one set enables a credible two-set chain for teammate         | Apparent two-set chain is based on false ownership assumptions, or teammate cannot recognize it |
| Declaration uncertainty     | Exact known assignment wins immediately                                 | Team has all cards but exact ownership uncertain                                                |
| Set saturation              | All six cards proven or highly inferred opponent-held                   | One teammate actually holds a card or joint ownership probability is weak                       |
| Selective forgetting        | Repeated event chains reinforce useful memory                           | Forgotten transfer invalidates old ownership deduction                                          |
| Endgame and voting          | Legal choices under the latest engine rules                             | Private eligibility/ballot leakage; inappropriate system actions                                |

Use reachable replay-derived states wherever possible. Preserve the full seat-specific exposure history and actual memory realization preceding the checkpoint. Constructed states must specify what each player could have observed; never seed the actor with a hidden full-state-derived belief. Keep counterexamples and held-out variants for every family.

The curriculum is rare-event assistance, not a reward for matching intended actions. A strategically correct action may legitimately differ from a heuristic expected move. Ground labels for tactical fixtures in a provable legal forced sequence or robust belief-conditioned expected win-rate estimates. Label unresolved scenarios indeterminate.

Optional offline counterfactual evaluations:

- Generate a bounded set of feasible hidden worlds from the evaluating seat's information, not the actual private cards.
- Compare candidate legal actions against common sampled worlds and frozen seat-specific opponent/teammate policies.
- Record rollout count, confidence intervals, seeds, policy assumptions and uncertainty.
- Use results for evaluation or optional explicitly separate teacher supervision.
- Do not use such search during every live inference. Tactical lookahead and confidence-gated overrides remain deferred until evidence of need.

### D14. Resource-conscious training budgets

Do not commit to millions of games before measuring the simulator. Budget by accepted transitions, current-policy decisions, wall-clock limits, RAM and accelerator memory. The following are initial gates, not performance promises.

| Profile  | Proposed maximum                                                                                | Purpose                                         |
| -------- | ----------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| unit     | Small deterministic fixtures only                                                               | Rules, labels, memory, masks, reward accounting |
| smoke    | 100 games, 1-2 environments                                                                     | End-to-end dataset/rollout/optimizer plumbing   |
| pilot    | 1,000 games, initially 1-4 environments                                                         | Throughput and baseline behavior                |
| belief   | 1,000-10,000 synthetic games initially                                                          | Supervised validation learning curve            |
| RL pilot | 100,000 eligible current-policy decisions or a configured wall-clock cap, whichever comes first | First measurable learning curve                 |
| standard | Configured after pilot; up to 1 million decisions as a planned experiment                       | Multi-seed policy comparison                    |
| scale    | Explicit operator-approved compute budget only                                                  | Expand if improvement supports cost             |

The profile limits are independent of the engine eval profiles. Do not launch massive stress/exhaustive simulator runs as a side effect of training. Keep long experiments outside ordinary CI.

Record simulator games/sec and accepted transitions/sec, decision throughput, sequence-length percentiles, reconstruction/sampling/forward latency, memory usage, GPU utilization where relevant, disk footprint and checkpoint sizes. Estimate realistic experiments:

```text
rollout_seconds ~= target_eligible_decisions / measured_decisions_per_second
total_seconds ~= rollout_seconds + measured_optimizer_seconds_per_update * updates
```

Report measured throughput and estimates separately. Simulation and long full-history reconstruction may be larger bottlenecks than the model parameters.

Optimization sequence: profile CPU bridge and simulator, use safe batched inference, bucket sequence lengths, bound joint sampling, reduce worker count if memory-bound, and only then consider accelerator or distributed scaling. Preserve full reconstruction and memory semantics; do not silently add caching or history truncation.

### D15. Evaluation protocol and promotion

#### D15.1 Evaluation categories

| Category    | Primary measures                                                                   |
| ----------- | ---------------------------------------------------------------------------------- |
| Gameplay    | Team win rate against frozen baselines, set differential, completed-game rate      |
| Ownership   | Unknown-card NLL, Brier score, top-1 accuracy and confidence calibration           |
| Memory      | Retention by age/set activity, expert completeness, leak resistance                |
| Risk        | Outcome of requests against high-threat targets at different confidence levels     |
| Cooperation | Mixed-team win rate, teammate opportunity recognition and turn allocation          |
| Tactical    | Provable forced-win accuracy, justified sacrifice rate, unnecessary sacrifice rate |
| Robustness  | Rare phases, vote/assignment timers, opponent diversity, unseen deals              |
| Efficiency  | Throughput, inference/reconstruction percentiles, memory footprint                 |
| Reliability | Illegal-action rate, truncation rate, deterministic replay, leakage                |

Actual match wins are primary; report truncations separately and present win rates both among completed games and conservatively with incomplete games visible. Do not count truncated/failed games as completed wins or ties.

Use multiple independent training seeds (suggested minimum three for comparison), paired evaluation deals, rotated seats/team assignments, and fixed frozen opponent policies. Calculate game-level confidence intervals; paired or grouped bootstrap for correlated deal variants. Do not use row-level independence assumptions.

#### D15.2 Promotion gates

All numerical quality gates below are candidate acceptance criteria to agree before the run:

1. Zero detected rule violations, action-mask mismatches and hidden-information leaks in the required deterministic tests.
2. Exact deterministic replay on fixed seeds and action sequences.
3. Expert memory retains all legitimate observed events; lower ratings forget only according to configured seeded behavior.
4. Ownership model improves held-out unknown-card NLL versus registered baselines and reports meaningful calibration.
5. Actor improves held-out win rate against fixed baselines or retains comparable performance while reducing cost, with uncertainty reported.
6. No unacceptable decline in tactical negative controls, completion rate, mixed-team reliability or latency.
7. Difficulty calibration displays a reasonable strength trend across ratings; report inversions with uncertainty instead of pretending monotonicity is proven.

Compare paired effects rather than requiring arbitrary perfect tactical accuracy. Set exact margins and sample counts before the locked evaluation. Example promotion rule to consider: positive paired win-rate improvement with a confidence interval excluding zero against the primary reference, plus no material regression on designated guardrail benchmarks. If evaluation is inconclusive, keep the previous checkpoint.

#### D15.3 Ablation order

1. Random and heuristic agents.
2. MLP actor-critic versus small Transformer under comparable training budgets.
3. GRU and LSTM only if useful for a controlled architecture comparison.
4. Ownership supervision on/off.
5. Belief-only versus belief plus strategic features.
6. Fixed memory window versus adaptive forgetting.
7. Opponent-saturation eviction off/on.
8. R0, R1 and R2 reward variants.
9. Natural self-play versus bounded curriculum.
10. Single latest opponent versus mixed population.

For comparisons, fix seed groups, observation semantics, training budget and evaluation population. Use equal-width and approximately equal-parameter comparisons where justified, and disclose parameter count and runtime. Do not simultaneously alter multiple factors without marking the experiment as exploratory.

### D16. Reproducibility and artifacts

Proposed training directory:

```text
ml/
  configs/
    datasets/
    memory/
    rewards/
    models/
    experiments/
  literature_ai/
    environments/
    data/
    memory/
    reasoning/
    models/
    training/
    evaluation/
  tests/
evals/
  models/
    fixtures/
    configs/
    results/
artifacts/                 # large/private artifacts gitignored
  datasets/
  checkpoints/
  runs/
    <run_id>/
      config.json
      manifest.json
      metrics.jsonl
      training_report.md
      evaluation_summary.json
```

Pin environment dependency versions, engine commit, Python runtime, PyTorch version, dataset checksum, feature/memory schemas, random seeds, device and configuration. Save checkpoints atomically with weights, optimizers, training step, model version and RNG state. Record whether exact continuation is supported; if not, resume at a clean rollout boundary with a new recorded seed namespace. Keep former promoted checkpoints unchanged.

Private ownership truth and raw trajectory data are not committed to Git. Only dataset manifests, small sanitized fixtures, configurations, tooling and permitted aggregate reports belong in version control.

A final training report must contain:

- Exact commands/configuration, artifact hashes and engine revision.
- Total games, accepted transitions, eligible decisions, wall time and hardware.
- Terminal outcomes, truncation/failure rates and curriculum mixture.
- Loss curves, learning curves and baseline comparisons with uncertainty.
- Memory retention, joint belief confidence, tactical and cooperation results.
- Model parameter count and measured inference/reconstruction cost.
- Known weaknesses, unsuccessful experiments and follow-up proposals.

No benchmark or convergence claim should appear unless produced by an actual run.

### D17. Mandatory tests before training at scale

- Bridge reset/step/replay parity with the authoritative engine.
- Ownership labels exactly aligned with decision-time state.
- Privacy invariance under hidden-state changes that preserve authorized observations.
- Deterministic memory outcomes for identical seeds/inputs and expert no-loss retention.
- Single forgetting pass per event; no stale beliefs after eviction.
- Constraints sound when requests fail, transfers succeed and forgotten intervals exist.
- Joint-belief feasibility or explicit unavailable status; no false certainty from unsupported independent marginals.
- Strategic feature shape, orientation, finite values and missing-value masks.
- Correct legal candidate ordering and fully masked invalid choices.
- Correct terminal and set rewards for every teammate, including empty-handed players.
- No double rewards at terminal transition or retry.
- Per-seat gap return/GAE tests and valid truncation handling.
- Frozen policy ratio parity at unchanged checkpoint; noncurrent-policy samples excluded.
- Finite optimizer smoke run, checkpoint round-trip and repeatable evaluation.
- Tactical positive and negative controls for dangerous targets, teammate opportunities and sacrifices.
- Data split integrity, deterministic manifests and model configuration validation.

CI runs small CPU tests only. Long self-play, tuning, full model comparison and tournaments require explicit configured budgets.

### D18. Training decisions and limitations

| Decision                                              | Current status                                                                |
| ----------------------------------------------------- | ----------------------------------------------------------------------------- |
| Full belief reconstruction                            | Approved architectural decision                                               |
| Transformer target and MLP baseline                   | Proposed initial implementation                                               |
| Supervised ownership pretraining then MAPPO           | Proposed training design                                                      |
| Dominant shared match reward plus smaller set rewards | Proposed initial numeric values; validate R0/R1/R2                            |
| Separate neural threat/opportunity/intent heads       | Not required initially                                                        |
| Opponent-set saturation                               | Thresholds and summary behavior require validation/approval                   |
| Tactical reward/gating                                | Train positive and negative scenarios; live tactical solver/override deferred |
| Exact model quality, sample size and compute          | Unknown until pilots                                                          |
| Production human game logs                            | Excluded until consent, retention, deletion and access policies are approved  |

This draft defines training only. It does not authorize game rule changes, new application functionality, production logging, paid compute, or deployment. The first implementation should stop at a reproducible CPU pilot, verify all contracts, and scale only according to measured improvements and resource use.
