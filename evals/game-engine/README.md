# Game engine evaluation

Standalone, deterministic evaluation infrastructure for `@literature/game-engine`.

This suite complements the conventional unit tests in `packages/game-engine/tests/`. It does not replace them, and it does not reimplement game rules.

## Relationship to unit tests

- Unit tests remain the fast developer check for engine internals.
- This directory adds JSON scenarios, generated combinations, replay fixtures, simulation profiles, a programmatic runner, and saved reports.
- Expected outcomes come from `docs/RULES.md` and the approved engine contract in `docs/GAME_ENGINE.md`.
- Replay snapshots are regression baselines, not independent proofs of rule correctness.

## Layout

- `schemas/` versioned JSON schemas
- `configs/` smoke, standard, extended, stress, exhaustive profiles
- `tests/` handcrafted scenarios by category
- `generators/` catalog, request, matrix, timer, privacy, legality, property, and simulation generators
- `helpers/` fixture construction, schema checks, and scenario execution
- `results/` generated run output

Future evaluation packages can live beside this one as `evals/convex/`, `evals/bots/`, `evals/models/`, and `evals/ratings/`.

## Execute

Default profile is `standard`:

```bash
npm run eval:game-engine
npm run eval:game-engine -- --profile smoke
npm run eval:game-engine -- --profile standard
npm run eval:game-engine -- --category declarations
npm run eval:game-engine -- --scenario REQ-SUCCESS-001
npm run eval:game-engine -- --seed 12345
npm run eval:game-engine -- --games 250
npm run eval:game-engine -- --fail-fast
```

`extended`, `stress`, and `exhaustive` are opt-in. Do not run the million-game profile as part of ordinary development.

Programmatic use:

```ts
import { runGameEngineEvals } from './runner.ts'

const result = await runGameEngineEvals({ profile: 'smoke' })
```

Importing the runner does not start an evaluation.

## Creating scenarios

1. Choose a `fixtureRef` or an initialization setup.
2. Write the command sequence.
3. Specify expected acceptance, error codes, and assertions from the rules.
4. Do not copy expected results from the engine under test.

Normal fixtures must satisfy engine invariants. Constructed rare states are not assumed to be reachable unless they were produced by legal transitions.

## Failures and regression

A failed run records the scenario ID, expected and actual results, and a reproduction command. Keep regression fixtures after a defect is fixed. Do not regenerate expected behavior to match a changed implementation.

## Reuse

- Convex tests can reuse the same JSON scenarios and fixture refs once a backend adapter exists.
- Replay fixtures can later drive a PettingZoo or other headless environment.
- Simulation agents consume authorized observations only.

## Measured runtime

On the development machine used for this implementation (Node 22.20.0):

- smoke: 1.6 seconds, 646 deterministic cases, 100 simulated games
- standard: 10.0 seconds, 649 deterministic cases, 1,000 simulated games

These are measured results from completed runs, not estimates for stress or exhaustive profiles.

## Coverage limits

- Untimed teammate-selection and endgame-idle recovery remain unspecified in RULES.md section 18 and are not given invented timeouts.
- Convex, bots, ratings, and neural evaluation are out of scope here.
- Exhaustive profiles do not enumerate the full game tree.
- AI.md is an unapproved draft and is not an evaluation requirement.
- Handcrafted JSON fixtures cover critical rule examples. Broader card, request, timer, privacy, matrix, scoring, initialization, and invalid-input coverage is generated.
- Replay fixtures are recorded engine trajectories used as regression baselines.
- Mutation testing reuses `packages/game-engine` and runs only when a profile sets `runMutation`.
- Smoke and standard simulate `random-legal`. Extended and larger profiles simulate `mixed`. Additional strategy configs live in `configs/simulations/`.
