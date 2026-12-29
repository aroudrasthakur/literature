# Literature — Model Training Specification

**Version:** 0.2 (Phase 0)  
**Date:** 2026-12-26  
**Status:** Data-use decisions are approved. Model and training choices remain proposals. Training has not started.  
**Related:** [DATASET.md](DATASET.md), [DATA_GENERATOR.md](DATA_GENERATOR.md), [DATASET_EVALS.md](DATASET_EVALS.md), [AI.md](AI.md) (unapproved draft)

The labels **Approved**, **Default**, **Proposed** and **Deferred** are defined in [DATASET.md](DATASET.md) section 1.

## 1. Objective

Train an agent that plays Literature competitively under imperfect information and configurable memory. Winning is the primary objective.

The model architecture belongs in AI.md, which is still an unapproved draft. This document covers how training uses data. It does not approve an architecture, and it adds no neural networks.

- Train a game-specific network from scratch. Do not fine-tune a general-purpose language model.
- Do not begin large-scale training until the dataset passes its release gates.
- Training intake consumes a sealed `literature-training-view/3` bundle. Actor inputs stay on the allowlist. Restricted provenance, seeds and hidden hands stay outside those inputs. After transfer, revalidate the portable bundle before training.

## 2. Stages

| Stage | Work                              | Data                                          | Status       |
| ----- | --------------------------------- | --------------------------------------------- | ------------ |
| 1     | Dataset generation                | [DATA_GENERATOR.md](DATA_GENERATOR.md)        | Phase 3 done |
| 2     | Ownership pretraining             | Natural, non-privileged games                 | **Proposed** |
| 3     | Imitation of approved policies    | Approved policies' `ACT` decisions            | **Proposed** |
| 4     | Reinforcement learning with MAPPO | Fresh on-policy rollouts                      | **Deferred** |
| 5     | Tactical curriculum               | Targeted scenarios, as controlled experiments | **Deferred** |

Offline data cannot stand in for on-policy rollouts. Actions recorded from another policy have the wrong probabilities for PPO updates.

## 3. Reading data

**Approved.**

- Load actor features only through the allowlisted loader in [DATASET.md](DATASET.md) section 5.
- A Python loader must pass the same fixtures as the TypeScript reference loader.
- Keep targets in a separate object that the actor's forward pass cannot receive.
- A centralized critic may read restricted tables through its own loader. It must share no feature-building code path that could route hidden data to the actor.
- Do not reimplement the engine, public projection or memory in Python.

## 4. Data selection

### 4.1 Ownership prediction

**Approved.** Start from natural games with authorized policies only: random, heuristic and mixed-strength rosters.

- Compute loss only where `unknownMask` is true. Report accuracy on unknown cards separately, so known cards do not inflate it.
- Truncated games are included, because their pre-action labels are valid.
- Long games supply more decisions. Weight or cap decisions per game, and report which was used.
- What players do is evidence about what they hold, so a model learns the habits of the policies in its data. Report results by policy type and on held-out policies.

Targeted data may be added later if a separate evaluation shows that calibration on natural held-out games does not worsen. It is not permanently excluded.

### 4.2 Imitation

**Approved.** Use decisions only when all of these hold:

- The policy is on an approved list, with recorded strength against fixed baselines.
- `informationRegime` is `authorized`.
- `disposition` is `ACT`. `WAIT` is excluded initially and kept for later work.

Random actions and privileged scripted actions are never expert demonstrations. Forced decisions with one legal action are excluded from default imitation and kept for ownership and value use. Imitation training reads only the stored training split. Validation is used only for validation. Test records stay unused until a held-out evaluation.

An action chosen with full memory is not a demonstration for a low-memory agent. Pair each action only with the retained evidence that produced it.

### 4.3 Value estimation

- Values describe the policies that generated the data, not optimal play. Record which policies they represent.
- Use outcome targets only from finished games.
- Dropping truncated games removes long, cautious play from the sample and can bias values. Report the truncated share by policy type beside every value result.
- No trainer uses the offline value labels yet. The centralized critic is trained on MAPPO rollouts and needs the full hands, which training views do not contain.

### 4.4 Tactical data

- Targeted scenarios, authored deals and branches support curricula and controlled experiments.
- Keep `actual_state` rollout results out of training targets for decisions. They reflect cards the player could not see.
- The tactical holdout is never used for training, tuning or threshold selection.
- The training loader refuses `tactical_holdout` and never joins `literature-tactical/1` rows into actor inputs.
- Experimental, unsupported, inconclusive and `actual_state` tactical rows are not policy targets.

## 5. Memory and difficulty

**Approved.** One TypeScript memory implementation produces retained evidence, and training consumes it. Phase 4 stores those snapshots in `literature-dataset/2`. The generator is `0.6.0`, memory `symbolic-v1.1` and belief provider `symbolic/1.1`. A versioned adapter reconstructs `literature-training-view/3` from those tables. Training consumes those ego-relative actor inputs. Python schema version 1 is retired. Silent conversion to version 1 is refused. Python does not reimplement projection or memory.

- V1 uses symbolic beliefs to bootstrap generation. V2 will use neural beliefs, as AI.md intends. V1 does not limit the final design.
- Record the memory configuration and provider version for every dataset and checkpoint.
- Moving to V2 changes what is forgotten. Retrain and re-evaluate. Do not mix V1 and V2 behaviour under one difficulty label.
- For reinforcement learning, reuse the exact retained evidence from the rollout when computing PPO ratios. Never resample forgetting.
- Difficulty 100 keeps all authorized evidence. It does not reveal hidden cards or imply perfect play.
- Difficulty is a setting. Playing strength is measured separately.
- Victories against `random-legal` are not evidence of optimal or human-level play.
- Lower-rating truncation and difficulty-strength calibration remain outstanding. They must be resolved or explicitly qualified before production mixed-difficulty generation.

## 6. Rewards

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

## 7. Self-play

**Deferred.** The intended order is: initialize the shared policy, play baselines, add self-play, keep a pool of past checkpoints, vary teammates and opponents, collect fresh rollouts, update, and evaluate against held-out opponents.

All six seats may share weights but need independent observations and memory. During play the actor runs without the critic or any hidden state.

## 8. Evaluation

Report with game-level confidence intervals, paired deals and rotated seats:

- Win rate and set difference against fixed baselines and held-out policies.
- Ownership log loss, Brier score and calibration on unknown cards.
- Request success and declaration accuracy.
- Tactical results, split by positive, negative and ambiguous cases.
- Results by difficulty, with retention and strength reported separately.
- Illegal action rate and inference latency.

Evaluate tactics by outcome estimates. Do not count a sacrifice as a success because it happened, or an action as correct because it worked in one hidden state.

## 9. Experiment records

Record the dataset release and checksum, engine commit, ruleset fields, memory and provider versions, selection filters, reward configuration, hyperparameters, seeds, results and checkpoint IDs.

Runs are logged locally and, optionally, in Weights & Biases; see [OBSERVABILITY.md](../ml/OBSERVABILITY.md). Checkpoints use PyTorch during development. Production training settings are described in [TRAINING_PIPELINE.md](../ml/TRAINING_PIPELINE.md). ONNX export is **Deferred** until numerical equivalence is checked.

## 10. Risks to training correctness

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

## 11. Open decisions

- Strength threshold for the approved imitation list.
- Decision weighting for long games.
- Where the V2 provider runs during rollouts, since the memory store is in TypeScript and training is in Python.
- Experiment tracker.
- All model choices listed in AI.md section 20.
