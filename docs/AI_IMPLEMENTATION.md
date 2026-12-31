# Literature AI: implemented model architecture and training infrastructure

This note records the untrained model architecture and the training infrastructure implemented from the current repository contracts. [AI.md](AI.md) and [TRAINING.md](TRAINING.md) remain unapproved drafts. [RULES.md](RULES.md) and [GAME_ENGINE.md](GAME_ENGINE.md) stay authoritative for gameplay. The engine ruleset is `literature-6p-v1.1` version `1.2`.

The implementation can accept future datasets, run bounded supervised ownership updates, clone demonstrations with fresh forward passes, collect legal engine-backed rollouts, apply MAPPO updates, execute mixed-opponent self-play, and evaluate checkpoints without updating weights. It does not generate bulk datasets, run full training experiments, deploy, or change Convex or frontend code. Production view bundles are streamed by the training pipeline, with the optional settings in [ml/TRAINING_PIPELINE.md](../ml/TRAINING_PIPELINE.md).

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
| P2 fixture evaluation readiness            | Complete except production dataset intake |
| Training correctness and integration fixes | Complete and verified on bounded fixtures |

## Programmatic interface

`LiteratureAgent` remains the inference surface:

- `LiteratureAgent.create(seat_id, difficulty, seed)` initializes independent seat state and randomly initialized weights without resetting the process-wide Torch RNG.
- `observe(observation)` ingests an authorized observation, reconstructs beliefs, applies at most one forgetting pass, and reconstructs again if evidence was evicted.
- `select_action(observation)` scores only engine-legal candidates and returns `None` when the seat cannot act.
- `critic_value(critic_input)` evaluates the separate centralized critic.
- `reset()` clears seat memory between games.
- `save()` / `load()` persist model weights and configuration.

`TrainablePolicy` is the gradient-enabled training surface over the same Transformer, actor, and critic. Inference still uses evaluation mode and `torch.no_grad()`. Training uses a separate forward path.

Actor inference never reads `CriticInput`. Privileged keys such as `hands` and `trueOwners` are rejected by the observation parser. Protected critic state is available only through the bridge `critic` operation and `LiteratureAECEnv.critic_state`.

## Training interfaces

- `TrainingConfig` validates typed experiment settings, CPU defaults, resource limits, stage dependencies, and ruleset versions. Unknown fields are rejected.
- `ExperimentLogger` writes live metrics to one folder per run, and optionally to Weights & Biases. It is off by default; see [OBSERVABILITY.md](../ml/OBSERVABILITY.md).
- `EngineBridge` keeps a persistent Node process around `@literature/game-engine`. One process can hold many games, which are addressed by environment number and played in batches.
- `ParallelCollector` plays many games at once and scores their decisions together. [TRAINING_PIPELINE.md](../ml/TRAINING_PIPELINE.md#reinforcement-learning) describes its settings.
- `LiteratureAECEnv` exposes a PettingZoo AEC loop with logical clocks and explicit termination or truncation.
- `InMemorySupervisedDataset` and JSONL loaders validate future supervised examples without creating them.
- Supervised and imitation training follow the stored split: `train` records are optimized, `validation` records select the model, and `test` records are read only by the held-out evaluation command. Only version 1 fixtures, which store no split, are divided by deal group. A validation game that the starting checkpoint was trained on is refused. Training data is never reused as validation.
- `train_behavior_cloning` reconstructs each demonstration independently from that demonstration's authorized observation and exact retained history, then performs a fresh forward pass for every minibatch.
- `RewardTracker` implements R0 and R1. R2 shaping stays disabled.
- `collect_policy_rollout` stores the original behavior log probability, value, authorized observation, retained memory, timestamp, legal candidate order, and action mask.
- Recomputed masked log probabilities must match stored behavior values within `1e-5`. Mismatched rollouts are rejected.
- `compute_rollout_advantages` builds per-seat GAE on the accepted-transition timebase from [TRAINING.md](TRAINING.md): `k = u - t`, `R_gap = sum gamma^j r[t+j]`, and GAE uses `(gamma * lambda)^k`.
- Natural termination applies the terminal reward once and bootstraps with value 0. Transition caps, decision caps, and wall-clock caps bootstrap from the actual boundary critic state for every seat.
- `mappo_optimize` applies clipped PPO updates with a centralized critic. Only current-policy decisions enter the actor loss. The belief encoder stays frozen unless joint training is enabled.
- Stage order is supervised, imitation, MAPPO, self-play, then optional joint encoder fine-tuning. Later stages load the preceding checkpoint unless random initialization is explicitly allowed for smoke tests.
- `OpponentPopulation` executes current, random, and frozen checkpoint policies with independent seat memory. Heuristic agents remain unimplemented.
- `CurriculumScheduler` advances only after the configured evaluation match count is recorded.
- Training checkpoints are written atomically and include model, optimizer, schema, reward, curriculum, population, and RNG state. Resume restores a completed epoch or minibatch for supervised and imitation training, and a clean rollout boundary for MAPPO and self-play.
- Evaluation lives in `literature_ai.training.evaluation_runner` and `evals/ai/`.

## Correctness contracts

### Stateless imitation reconstruction

Each demonstration is an independent decision-time snapshot. `reconstruct_from_retained` consumes the authorized observation, exact retained events, difficulty, forgotten-request flag, and timing metadata. It does not ingest later observations, rerun stochastic forgetting, or reuse another example's `SeatMemory`. Training and validation both use this path. Future or out-of-order retained events are rejected. Privileged keys never enter actor inputs.

### Evaluation match compositions

- Mode `vs_random`: Team A is three copies of the evaluated policy and Team B is three independent random legal agents. Team assignments are swapped on the paired deal.
- Mode `vs_historical`: Team B uses a frozen historical checkpoint.
- Mode `vs_heuristic`: the other team is one of the dataset generator's heuristics, `heuristic-basic`, `heuristic-balanced`, `heuristic-bold` or `heuristic-cautious`. It runs in the engine process and sees only its own seat's memory and observation.
- Mode `mixed`: mixed policy assignments. Mixed-team results are not reported as standalone model-versus-opponent win rates.

Winners and scores come from the engine status payload. Truncated or failed matches are excluded from completed-game win rates. If no games complete, win rate is unavailable rather than `0`. Request, declaration, timeout, and illegal-action metrics are measured from the engine's transitions, for each team. [TRAINING_PIPELINE.md](../ml/TRAINING_PIPELINE.md#gameplay-evaluation) defines them. Rates without any event are `null`.

Belief evaluation aggregates card-level unknown-owner statistics across the full evaluated population. Calibration is computed from the pooled predictions. The uniform-owner baseline gives the same probability to every eligible owner: for training views, the other seats that still hold cards. Constraint violations are measured on the raw prediction, before masking. Definitions are in [OBSERVABILITY.md](../ml/OBSERVABILITY.md).

Evaluation loads the architecture stored in the checkpoint and does not update model parameters.

### Checkpoint resumption

Fresh training, stage initialization, interrupted-stage resumption, evaluation loading, and historical-opponent loading are separate modes. Stage initialization restores weights only. Interrupted supervised and imitation runs restore optimizer state, epoch or minibatch progress, and sample-order RNG. MAPPO and self-play resume from the next unused rollout seed and the saved update index. Self-play also restores actor and critic optimizers, population, curriculum, snapshot counters, seat RNG streams, opponent sampling, and difficulty sampling. Mid-game and mid-minibatch restoration are not claimed.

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

## Documentation conflicts

These conflicts are reported rather than silently resolved:

- Split grouping: training intake isolates splits by `dealGroupId`. The same `gameId` also cannot cross splits.
- Unknown ownership: dataset training uses `unknownMask` from the training view. Live-observation smoke fixtures still carry the older `unknownOwnerMask` field.
- Memory ownership: dataset training and live actor selection consume TypeScript-reconstructed actor inputs. Python does not rebuild `/2` memory. Strategic features on the actor-input path remain zeros.
- Paired deals: the bridge deals with the generator's streams, so the same evaluation seed produces the same deal for both sides.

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

- Production dataset generation and validation are pending the separate dataset pipeline.
- No production inference worker or Convex integration.
- Resume restores a completed supervised epoch, a completed imitation minibatch, or a clean rollout boundary. It does not restore an in-progress engine match.
- Cross-device bitwise reproducibility is not claimed.
- PettingZoo observation and action spaces are placeholders; callers use authorized engine dictionaries and legal candidate lists.
- R2 reward shaping remains disabled.
- Curriculum fixtures describe scenarios and do not prescribe preferred actions. Custom 4-3 tactical starts are not available through the current bridge. Curriculum stages do not currently supply difficulty overrides.
- Evaluation games run to their end, with a limit of 2,000 transitions. Truncated games are reported and left out of win rates.
- Vote tallies are reported only when public `vote_result` events are observed.
- Production dataset generation remains owned by the separate dataset pipeline. Dataset training consumes `literature-training-view/3` records. Live inference uses the TypeScript actor input from the same memory implementation.
- Joint set estimates use logical proof plus bounded capacity-aware sampling, not a calibrated posterior.
- Possession and near-completion features use Poisson-binomial estimates from card marginals.
- Declaration assignments are scored as joint legal mappings; the untrained actor has not learned which mapping is correct.
- Forgotten request history disables current-owner claims that would require a complete transfer record.

## Setup and tests

See [ml/README.md](../ml/README.md) and [DATASET_CONTRACT.md](DATASET_CONTRACT.md).
