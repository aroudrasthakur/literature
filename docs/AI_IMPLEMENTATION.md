# Literature AI: implemented model architecture and training infrastructure

This note records the untrained model architecture and the training infrastructure implemented from the current repository contracts. [AI.md](AI.md) and [TRAINING.md](TRAINING.md) remain unapproved drafts. [RULES.md](RULES.md) and [GAME_ENGINE.md](GAME_ENGINE.md) stay authoritative for gameplay. The engine ruleset is `literature-6p-v1.1` version `1.2`.

The implementation can accept future datasets, run bounded supervised ownership updates, optionally clone demonstrations, collect legal engine-backed rollouts, and apply MAPPO updates. It does not generate bulk datasets, run full training experiments, deploy, or change Convex or frontend code.

## Implemented phases

| Phase                                      | Status   |
| ------------------------------------------ | -------- |
| 0 Repository audit                         | Complete |
| 1 Python workspace and contracts           | Complete |
| 2 External episodic memory                 | Complete |
| 3 Symbolic deduction                       | Complete |
| 4 Belief reconstruction                    | Complete |
| 5 Strategic features                       | Complete |
| 6 Transformer and ownership head           | Complete |
| 7 Actor and centralized critic             | Complete |
| 8 Model integration                        | Complete |
| 9 Intensive architecture tests             | Complete |
| Training infrastructure                    | Complete |
| Differentiable training interfaces         | Complete |
| Engine-backed PettingZoo environment       | Complete |
| Dataset contracts and collation            | Complete |
| Supervised ownership training              | Complete |
| Optional behavior cloning                  | Complete |
| Rewards, rollouts, GAE, and MAPPO          | Complete |
| Self-play, curriculum, checkpoints, runner | Complete |
| Bounded CPU smoke tests                    | Complete |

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

- `TrainingConfig` validates typed experiment settings, CPU defaults, resource limits, and ruleset versions.
- `EngineBridge` keeps a persistent Node process around `@literature/game-engine`.
- `LiteratureAECEnv` exposes a PettingZoo AEC loop with logical clocks and explicit termination or truncation.
- `InMemorySupervisedDataset` and JSONL loaders validate future supervised examples without creating them.
- `train_supervised` applies masked ownership cross-entropy, validation, early stopping, and calibration metrics.
- `train_behavior_cloning` is optional and requires demonstration fixtures.
- `RewardTracker` implements R0 and R1. R2 shaping stays disabled.
- `collect_policy_rollout` stores authorized observations, retained memory, frozen belief features, legal candidate order, and behavior-policy log probabilities.
- `compute_rollout_advantages` builds per-seat GAE on the accepted-transition timebase.
- `mappo_optimize` applies clipped PPO updates with a centralized critic. The belief encoder stays frozen unless joint training is enabled.
- `OpponentPopulation`, `CurriculumScheduler`, training checkpoints, and `literature_ai.training.runner` provide the remaining orchestration.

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

A handwritten two-example supervised fixture reduced unknown-card NLL from 1.7654 to 0.3879 over 6 CPU epochs. A 3-decision MAPPO smoke update reported ratio mean 0.9995 and clip fraction 0.0. Those measurements only show that the training code can update parameters. They are not evidence of gameplay competence.

## Experimental defaults

Memory capacities, forgetting hazards, and the 12 strategic features follow the draft proposals in `AI.md`. Opponent-set saturation is implemented as a configurable interface and remains disabled. Unknown joint confidence does not increase eviction. Rating 100 retains the complete authorized history and does not truncate it to a fixed context window.

MAPPO smoke defaults are learning rate `3e-4`, gamma `0.99`, GAE lambda `0.95`, clip `0.2`, entropy coefficient `0.01`, value coefficient `0.5`, and gradient clip `0.5`. The supervised belief encoder stays frozen unless joint encoder training is explicitly enabled.

Behavior-policy log probabilities are recomputed from the stored observation, retained memory realization, and frozen belief features. The documented absolute tolerance is `1e-5`.

## Remaining limits

- No bulk dataset generator, demonstration generator, or full training experiment.
- No production inference worker or Convex integration.
- Resume restores a clean rollout boundary, not an in-progress engine match.
- PettingZoo observation and action spaces are placeholders; callers use authorized engine dictionaries and legal candidate lists.
- Heuristic demonstration agents are not implemented.
- R2 reward shaping remains disabled.
- Curriculum fixtures describe scenarios and do not prescribe preferred actions.
- Joint set estimates use logical proof plus bounded capacity-aware sampling, not a calibrated posterior.
- Possession and near-completion features use Poisson-binomial estimates from card marginals.
- Declaration assignments are scored as joint legal mappings; the untrained actor has not learned which mapping is correct.
- Forgotten request history disables current-owner claims that would require a complete transfer record.

## Setup and tests

See [ml/README.md](../ml/README.md).
