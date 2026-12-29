# Evaluations

| Suite                        | Checks                                                | Documentation                                  |
| ---------------------------- | ----------------------------------------------------- | ---------------------------------------------- |
| `game-engine/`               | Engine rules, privacy, timers, replay and simulations | [game-engine/README.md](game-engine/README.md) |
| `dataset/`                   | Generated games: legality, leaks, splits and quality  | [DATASET_EVALS.md](../docs/DATASET_EVALS.md)   |
| [`convex/`](#convex-backend) | Backend sessions, rooms and gameplay                  | Below                                          |
| [`models/`](#model-contract) | Contracts of the untrained model                      | Below                                          |
| [`ai/`](#ai-training)        | Training infrastructure and bounded match execution   | Below                                          |

Every suite writes its reports to its own `results/` folder. Those folders are created when needed and are not versioned. Measured results from past phases are in the [benchmark history](../benchmark/README.md).

## Convex backend

These evaluations reuse the backend test suite in `tests/convex/`. They do not duplicate assertions.

```bash
npm run eval:convex -- --profile smoke
npm run eval:convex -- --profile standard
```

- **smoke** (default): `hardening.test.ts` and `rooms.test.ts`, which cover session ownership, catch-up acknowledgments, bot job recovery, replay and rooms.
- **standard**: the full `tests/convex` suite.
- **extended**: currently the same files as standard. Run the game-engine extended checks separately.

Reports are written as JSON and Markdown. Deterministic seeds are owned by the game engine; Convex tests use the stored random tape for replay checks.

Cloud smoke tests against a development deployment are separate and must stay within the budgets in [CONVEX.md](../docs/CONVEX.md#19-hardening-notes).

## Model contract

Deterministic fixtures for the untrained Literature AI architecture. They check contracts, deduction, memory, and feature reconstruction. They do not measure learned playing strength.

- `models/fixtures/` handwritten JSON scenarios
- `models/tests/` pytest loaders that execute the fixtures through `ml/`

```bash
cd ml
uv run pytest ../evals/models/tests
```

## AI training

Independent evaluation and fixture checks for the training infrastructure. The profiles measure contracts, legality, and bounded match execution. They do not measure production playing strength.

```bash
cd ml
uv run python -m literature_ai.training.evaluation_runner --profile smoke --output ../evals/ai/results/smoke
uv run python -m literature_ai.training.evaluation_runner --profile smoke --seed 11
```

- **smoke**: fast correctness checks
- **standard**: broader deterministic coverage
- **extended**: more seeds and longer matches

Supported modes are `vs_random`, `vs_historical`, and `mixed`. Mode `vs_heuristic` is unavailable until heuristic agents exist in `ml/`. Win rates are attributed to the evaluated policy, and truncated matches are excluded from completed-game win rates.

Handwritten contract fixtures live in `ai/fixtures/`. They follow dataset schema version 1, which production training no longer accepts, and do not replace the production dataset.
