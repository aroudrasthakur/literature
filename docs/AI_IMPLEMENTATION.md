# Literature AI: implemented model architecture

This note records the untrained model architecture implemented from the current repository contracts. [AI.md](AI.md) remains an unapproved draft. [RULES.md](RULES.md) and [GAME_ENGINE.md](GAME_ENGINE.md) stay authoritative for gameplay.

The implementation is ready to connect to later dataset and training work. It does not generate datasets, train, deploy, or change Convex or frontend code.

## Implemented phases

| Phase                            | Status   |
| -------------------------------- | -------- |
| 0 Repository audit               | Complete |
| 1 Python workspace and contracts | Complete |
| 2 External episodic memory       | Complete |
| 3 Symbolic deduction             | Complete |
| 4 Belief reconstruction          | Complete |
| 5 Strategic features             | Complete |
| 6 Transformer and ownership head | Complete |
| 7 Actor and centralized critic   | Complete |
| 8 Model integration              | Complete |
| 9 Intensive tests                | Complete |

## Programmatic interface

`LiteratureAgent` is the integration surface for a later simulator:

- `LiteratureAgent.create(seat_id, difficulty, seed)` initializes independent seat state and randomly initialized weights.
- `observe(observation)` ingests an authorized observation, reconstructs beliefs, applies at most one forgetting pass, and reconstructs again if evidence was evicted.
- `select_action(observation)` scores only engine-legal candidates and returns `None` when the seat cannot act.
- `critic_value(critic_input)` evaluates the separate centralized critic.
- `reset()` clears seat memory between games.
- `save()` / `load()` persist model weights and configuration.

Actor inference never reads `CriticInput`. Privileged keys such as `hands` and `trueOwners` are rejected by the observation parser.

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

## Experimental defaults

Memory capacities, forgetting hazards, and the 12 strategic features follow the draft proposals in `AI.md`. Opponent-set saturation is implemented as a configurable interface and remains disabled. Unknown joint confidence does not increase eviction. Rating 100 retains the complete authorized history and does not truncate it to a fixed context window.

## Remaining limits

- No simulator, dataset pipeline, supervised training, MAPPO, or self-play.
- No production inference worker or Convex integration.
- Joint set estimates use logical proof plus bounded capacity-aware sampling, not a calibrated posterior.
- Possession and near-completion features use Poisson-binomial estimates from card marginals.
- Declaration assignments are scored as joint legal mappings; the untrained actor has not learned which mapping is correct.
- Forgotten request history disables current-owner claims that would require a complete transfer record.

## Setup and tests

See [ml/README.md](../ml/README.md).
