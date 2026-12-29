# Literature AI: implemented model architecture and training infrastructure

This note records the untrained model architecture and the training infrastructure implemented from the current repository contracts. [AI.md](AI.md) and Part 2 of [TRAINING.md](TRAINING.md) remain unapproved drafts. [RULES.md](RULES.md) and [GAME_ENGINE.md](GAME_ENGINE.md) stay authoritative for gameplay. The engine ruleset is `literature-6p-v1.1` version `1.2`.

The implementation can load exported training views, run bounded supervised ownership updates, clone demonstrations with fresh forward passes, collect legal engine-backed rollouts, apply MAPPO updates, execute mixed-opponent self-play, and evaluate checkpoints without updating weights. It does not generate bulk datasets, run full training experiments, deploy, or change Convex or frontend code. No run on a production dataset has been made.

## Implemented phases

| Phase                                      | Status                                    |
| ------------------------------------------ | ----------------------------------------- |
| 0 Repository audit                         | Complete                                  |
| 1 Python workspace and contracts           | Complete                                  |
| 2 External episodic memory                 | Complete                                  |
| 3 Symbolic deduction                       | Complete                                  |
| 4 Belief reconstruction                    | Complete                                  |
| 5 Strategic features                       | Complete                                  |
| 6 Transformer and ownership head           | Complete                                  |
| 7 Actor and centralized critic             | Complete                                  |
| 8 Model integration                        | Complete                                  |
| 9 Intensive architecture tests             | Complete                                  |
| Training infrastructure                    | Complete                                  |
| Differentiable training interfaces         | Complete                                  |
| Engine-backed PettingZoo environment       | Complete                                  |
| Dataset contracts and collation            | Complete                                  |
| Supervised ownership training              | Complete                                  |
| Optional behavior cloning                  | Complete                                  |
| Rewards, rollouts, GAE, and MAPPO          | Complete                                  |
| Self-play, curriculum, checkpoints, runner | Complete                                  |
| Bounded CPU smoke tests                    | Complete                                  |
| P0 training correctness                    | Complete and verified on fixtures         |
| P1 training infrastructure                 | Complete and verified on bounded CPU runs |
| P2 fixture evaluation readiness            | Complete; no production dataset run yet   |
| Training correctness and integration fixes | Complete and verified on bounded fixtures |

## Programmatic interface

`LiteratureAgent` remains the inference surface:

- `LiteratureAgent.create(seat_id, difficulty, seed)` initializes independent seat state and randomly initialized weights without resetting the process-wide Torch RNG.
- `observe(observation)` ingests an authorized observation, reconstructs beliefs, applies at most one forgetting pass, and reconstructs again if evidence was evicted.
- `select_action(observation)` scores only engine-legal candidates and returns `None` when the seat cannot act.
- `observe_actor_input(payload)` and `select_actor_input(payload)` do the same for a TypeScript actor input, which already holds the retained history. Training and rollouts use this path. Only `observe` uses the Python `SeatMemory`.
- `critic_value(critic_input)` evaluates the separate centralized critic.
- `reset()` clears seat memory between games.
- `save()` / `load()` persist model weights and configuration.

`TrainablePolicy` is the gradient-enabled training surface over the same Transformer, actor, and critic. Inference still uses evaluation mode and `torch.no_grad()`. Training uses a separate forward path.

Actor inference never reads `CriticInput`. Privileged keys such as `hands` and `trueOwners` are rejected by the observation parser. Protected critic state is available only through the bridge `critic` operation and `LiteratureAECEnv.critic_state`.

## Training interfaces

- `TrainingConfig` validates typed experiment settings, CPU defaults, resource limits, stage dependencies, and ruleset versions. Unknown fields are rejected.
- `ExperimentLogger` writes live metrics to one folder per run, and optionally to Weights & Biases. It is off by default; see [OBSERVABILITY.md](../ml/OBSERVABILITY.md).
- `EngineBridge` keeps a persistent Node process around `@literature/game-engine`. Its operations are `reset`, `status`, `observe`, `actor_input`, `legal`, `critic`, `advance_clock`, `timer`, `step` and `close`. `actor_input` comes from `LiveActorSession` in `packages/simulator`.
- `LiteratureAECEnv` exposes a PettingZoo AEC loop with logical clocks and explicit termination or truncation.
- `InMemorySupervisedDataset`, `StreamingTrainingViews` and the JSONL loaders validate supervised examples without creating them. The runner currently loads the selected records into memory.
- Supervised and imitation training follow the stored split: `train` records are optimized, `validation` records select the model, and `test` records are not loaded. Only version 1 fixtures, which store no split, are divided by deal group. A validation game that the starting checkpoint was trained on is refused. Training data is never reused as validation.
- `train_behavior_cloning` reconstructs each demonstration independently from that demonstration's authorized observation and exact retained history, then performs a fresh forward pass for every minibatch.
- `RewardTracker` implements R0 and R1. R2 shaping stays disabled.
- `collect_policy_rollout` stores the original behavior log probability, value, authorized actor input with its retained history, timestamp, legal candidate order, and action mask.
- Recomputed masked log probabilities must match stored behavior values within `1e-5`. Mismatched rollouts are rejected.
- `compute_rollout_advantages` builds per-seat GAE on the accepted-transition timebase from [TRAINING.md](TRAINING.md) section D11.3: `k = u - t`, `R_gap = sum gamma^j r[t+j]`, and GAE uses `(gamma * lambda)^k`.
- Natural termination applies the terminal reward once and bootstraps with value 0. Transition caps, decision caps, and wall-clock caps bootstrap from the actual boundary critic state for every seat.
- `mappo_optimize` applies clipped PPO updates with a centralized critic. Only current-policy decisions enter the actor loss. The belief encoder stays frozen unless joint training is enabled.
- Stage order is supervised, imitation, MAPPO, self-play, then optional joint encoder fine-tuning. Later stages load the preceding checkpoint unless random initialization is explicitly allowed for smoke tests.
- `OpponentPopulation` executes current, random, and frozen checkpoint policies with independent seat memory. The heuristic policies in `packages/simulator` are not connected to the Python package, so a heuristic opponent is refused.
- `CurriculumScheduler` advances only after the configured evaluation match count is recorded. The runner does not record evaluations yet, so a run stays in its first curriculum stage.
- Training checkpoints are written atomically and include model, optimizer, schema, reward, curriculum, population, and RNG state. Supervised and imitation runs are saved only when they finish, so they can be extended but not recovered after an interruption. MAPPO and self-play resume from a clean rollout boundary.
- Evaluation lives in `literature_ai.training.evaluation_runner`. Its profiles are in `ml/configs/evaluation/`, then `evals/ai/configurations/`. No shipped profile sets a mode, so all of them run `vs_random`.

## Correctness contracts

### Stateless imitation reconstruction

Each demonstration is an independent decision-time snapshot. `reconstruct_from_retained` consumes the authorized observation, exact retained events, difficulty, forgotten-request flag, and timing metadata. It does not ingest later observations, rerun stochastic forgetting, or reuse another example's `SeatMemory`. Training and validation both use this path. Future or out-of-order retained events are rejected. Privileged keys never enter actor inputs.

### Evaluation match compositions

- Mode `vs_random`: Team A is three copies of the evaluated policy and Team B is three independent random legal agents. Team assignments are swapped on the paired deal.
- Mode `vs_historical`: Team B uses a frozen historical checkpoint.
- Mode `vs_heuristic`: unavailable until a heuristic controller exists in `ml/`.
- Mode `mixed`: mixed policy assignments. Mixed-team results are not reported as standalone model-versus-opponent win rates.

Winners and scores come from the engine status payload. Truncated or failed matches are excluded from completed-game win rates. If no games complete, win rate is unavailable rather than `0`. Request, declaration, timeout, and illegal-action metrics are measured from public transitions and stored actions. Metrics that cannot be measured are returned as `null` with an unavailable status.

Belief evaluation aggregates card-level unknown-owner statistics across the full evaluated population. Calibration is computed from the pooled predictions. The uniform-owner baseline gives the same probability to every eligible owner: for training views, the other seats that still hold cards. Constraint violations are measured on the raw prediction, before masking. Definitions are in [OBSERVABILITY.md](../ml/OBSERVABILITY.md).

Evaluation loads the architecture stored in the checkpoint and does not update model parameters.

### Checkpoint resumption

Fresh training, stage initialization, interrupted-stage resumption, evaluation loading, and historical-opponent loading are separate modes. Stage initialization restores weights only. A supervised or imitation checkpoint holds optimizer state, epoch or minibatch progress, and sample-order RNG, but it is written only at the end of the stage. MAPPO and self-play resume from the next unused rollout seed and the saved update index. Self-play also restores actor and critic optimizers, population, curriculum, snapshot counters, seat RNG streams, opponent sampling, and difficulty sampling. Mid-game and mid-minibatch restoration are not claimed.

Checkpoint loading validates architecture, ruleset, feature schema, memory schema, and required fields. The checkpoint `trusted` field is not treated as proof that deserialization is safe. Only local checkpoint files are loaded.

### Opponent controllers

Every seat controller returns the acting seat, selected candidate, policy identity, policy version, controller type, difficulty, and behavior log probability when defined. `current_policy_seats=None` means the default all-current assignment. An empty collection means zero current-policy seats. Training rollouts reject or resample matches with no current-policy seats. Uniform random legal actions record `P=1/N` and `logP=-log(N)`. Only verified current-policy decisions enter PPO actor optimization. Historical weights stay frozen. The historical model cache is capacity-bounded and does not delete checkpoint files on eviction.

### Difficulty sampling

Difficulty is an external-memory rating from 0 to 100. It is not a measured skill score. Approved documents do not define a precedence order, so training uses and records this explicit order:

1. explicit per-seat overrides
2. opponent-specific ratings
3. curriculum overrides, when a stage supplies one
4. configured weighted distributions
5. default fixed difficulty

Distribution weights must be finite, nonnegative, and sum to 1. Invalid distributions are rejected rather than normalized. Sampling uses a dedicated RNG stream and is stored in rollout, evaluation, and checkpoint metadata. Rating 100 retains the complete authorized history and still cannot observe hidden opponent cards.

The bridge gives every seat a TypeScript memory at rating 100. In rollouts and evaluation a lower rating therefore changes only the difficulty value the model reads. It does not forget anything.

## Documentation conflicts

These conflicts are reported rather than silently resolved:

- Split grouping: training intake isolates splits by `dealGroupId`. The same `gameId` also cannot cross splits.
- Unknown ownership: dataset training uses `unknownMask` from the training view. Live-observation smoke fixtures still carry the older `unknownOwnerMask` field.
- Memory ownership: dataset training and live actor selection consume TypeScript-reconstructed actor inputs. Python does not rebuild `/2` memory. Strategic features on the actor-input path remain zeros. A separate Python `SeatMemory` still exists behind `LiteratureAgent.observe`, although [TRAINING.md](TRAINING.md) Part 1 says not to reimplement memory in Python.
- Paired deals: the current bridge deals from a seed tape, so the same evaluation seed produces the same deal. [DATA_GENERATOR.md](DATA_GENERATOR.md) documents that tape as biased, and approved generator streams are not yet the deal source.

## Training bridge findings

**Status:** Open unless marked fixed. These affect games collected through `ml/bridge`. They do not affect the game engine or `packages/simulator`. Fixes are for the owner of `ml/` to decide.

Measured on 2026-12-26 at commit `50a639f`. Seats chose uniformly among legal actions.

| Issue                                      | Measured                                                                                   | Effect                                         |
| ------------------------------------------ | ------------------------------------------------------------------------------------------ | ---------------------------------------------- |
| Biased shuffle                             | 6,000 deals: mean chi-squared 226.0 per card (about 5 expected), 38 of 54 cards over 24.36 | Training sees a skewed set of deals            |
| Seed visible to seats                      | The default game ID was `train-<seed>`, part of every observation                          | **Fixed.** Default IDs are now a counter       |
| Stalled and failed games                   | Of 60 games: 30 finished, 15 raised an error, 15 hit a 5,000-transition cap                | Half of random-play games never reach a result |
| Clock does not move                        | Logical time stayed 0 except when a timer fired. Remaining time read 59.8 s against 32.9 s | Remaining time is always the full phase        |
| Repeated identical request is not recorded | 11 of 13,063 requests, in 11 of 60 games, even at difficulty 100                           | Full Python memory is not complete             |

- **Biased shuffle.** `tapeFromSeed` in `ml/bridge/engine_server.ts` is the generator described in [DATA_GENERATOR.md](DATA_GENERATOR.md) section 4.1, with the same cause and possible fix.
- **Stalled games.** `eligibleSeats` counts a seat whenever its legal-actions kind is not `none`, so a seat that has already voted, or cannot add anything, still counts. The environment always picks the first such seat, and `step(None)` makes no progress while any seat counts. 13 games stalled this way in `endgame_vote` and 2 in `endgame_idle`.
- **Failed games.** All 15 errors were `assignment ownerOptions cannot be empty`. The position is legal: a missing card has no possible teammate when both teammates have no cards, and the phase ends at its deadline.
- **Repeated requests.** The Python `SeatMemory` recognises a new request by a change in `latestRequest`, which the same request made twice in a row leaves unchanged. Rollouts now use the TypeScript actor input, which does record repeats, so this affects only `LiteratureAgent.observe`. In the engine's public view, a `turn_started` or `endgame_started` event at a revision above 0 marks a resolved request, repeated or not.

The other MAPPO blockers are in the [benchmark history](../benchmark/README.md#23-mappo-blockers).

## Tensor dimensions

| Tensor                          | Shape                                     |
| ------------------------------- | ----------------------------------------- |
| Ownership constraints / beliefs | `[54, 6]`                                 |
| Set-level beliefs               | `[9, 3]`                                  |
| Strategic features              | `[6, 9, 12]` in ego-relative player order |
| Card representations            | `[B, 54, 128]`                            |
| Ownership logits                | `[B, 54, 6]`                              |
| Actor candidate scores          | `[B, A]`                                  |
| Critic value                    | `[B, 1]`                                  |

Set-level categories are own-team controlled, contested, and opponent-team controlled. Joint confidence is marked unavailable when a feasible estimate cannot be produced. The implementation does not treat the mean of six card marginals as a joint probability.

## Measured size and CPU latency

Measured on this Windows CPU environment with the default untrained configuration, rating 100, empty retained history, and one authorized question-phase observation:

| Quantity               | Value                  |
| ---------------------- | ---------------------- |
| Transformer parameters | 327,986                |
| Actor parameters       | 166,273                |
| Critic parameters      | 68,097                 |
| Actor-path total       | 494,259                |
| Training total         | 562,356                |
| Mean `observe` latency | 77.3 ms over 8 repeats |

These numbers describe an untrained forward pass. They are not gameplay results.

A later bounded benchmark on the same machine measured observation reconstruction at 28.8 ms, actor inference at 13.9 ms, critic inference at 1.8 ms, and a 3-decision rollout at 1.24 decisions/second. Those figures are local smoke measurements only.

## Experimental defaults

Memory capacities, forgetting hazards, and the 12 strategic features follow the draft proposals in `AI.md`. Opponent-set saturation is implemented as a configurable interface and remains disabled. Unknown joint confidence does not increase eviction. Rating 100 retains the complete authorized history and does not truncate it to a fixed context window.

MAPPO smoke defaults are learning rate `3e-4`, gamma `0.99`, GAE lambda `0.95`, clip `0.2`, entropy coefficient `0.01`, value coefficient `0.5`, and gradient clip `0.5`. The supervised belief encoder stays frozen unless joint encoder training is explicitly enabled. Gamma `1.0` remains the episodic reference in the draft training specification; `0.99` is the current smoke default and is not claimed optimal.

Behavior-policy log probabilities are recomputed from the stored observation, retained memory realization, and frozen belief features. The documented absolute tolerance is `1e-5`. Default model dropout is `0.0`, and probability reconstruction runs in evaluation mode.

## Remaining limits

- No training has run on a production dataset.
- No production inference worker or Convex integration.
- Resume does not restore an in-progress engine match, or a supervised or imitation run that stopped before it finished.
- Cross-device bitwise reproducibility is not claimed.
- PettingZoo observation and action spaces are placeholders; callers use authorized engine dictionaries and legal candidate lists.
- Heuristic opponents are not available in `ml/`, and evaluation mode `vs_heuristic` is refused. Heuristic demonstrations come from exported views.
- R2 reward shaping remains disabled.
- Curriculum fixtures describe scenarios and do not prescribe preferred actions. Custom 4-3 tactical starts are not available through the current bridge. Curriculum stages do not currently supply difficulty overrides.
- Evaluation smoke matches are decision-capped and therefore usually truncated; incomplete matches are reported rather than hidden.
- Vote tallies are reported only when public `vote_result` events are observed.
- Production dataset generation belongs to `packages/simulator`. Dataset training consumes `literature-training-view/3` records. Live inference uses the TypeScript actor input from the same memory implementation.
- Joint set estimates use logical proof plus bounded capacity-aware sampling, not a calibrated posterior.
- Possession and near-completion features use Poisson-binomial estimates from card marginals.
- Declaration assignments are scored as joint legal mappings; the untrained actor has not learned which mapping is correct.
- Forgotten request history disables current-owner claims that would require a complete transfer record.

## Setup and tests

See [ml/README.md](../ml/README.md) and the training contract in [DATASET.md](DATASET.md) section 13.
