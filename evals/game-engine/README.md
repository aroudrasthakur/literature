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
- `generators/` catalog, request, declaration, voting, matrix, timer, privacy, legality, property, and simulation generators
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
npm run eval:game-engine -- --scenario LEG-COMPLETE-REQUESTS
npm run eval:game-engine -- --replay-failure evals/game-engine/results/<run-id>/failures.json
npm run test -w @literature/game-engine-evals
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

## Rules discrepancies

Evaluations follow RULES.md v1.1 and the approved engine interpretations. They do not invent mechanics for unspecified cases.

- GAME_ENGINE.md A4 is stricter than RULES.md 7.3: an empty-handed teammate is not a legal declared owner. RULES.md is unchanged until that wording is separately approved.
- RULES.md section 18 leaves untimed teammate-selection and endgame-idle recovery unspecified. Evaluations do not add timeouts or automatic choices for those states.
- GAME_ENGINE.md A1, A2, A3, and A5 are approved interpretations used by the engine contract.

## Coverage limits

- Convex, bots, ratings, and neural evaluation are out of scope here.
- Exhaustive profiles do not enumerate the full game tree.
- AI.md is an unapproved draft and is not an evaluation requirement.
- Handcrafted JSON fixtures cover critical rule examples. Broader coverage is generated and mapped in `coverage-matrix.json` to fixture IDs, generated case IDs, and executed results.
- Replay fixtures are recorded engine trajectories used as regression baselines.
- Mutation testing reuses `packages/game-engine` and runs only when a profile sets `runMutation`.
- Smoke and standard simulate `random-legal`. Extended and larger profiles simulate `mixed`. Additional strategy configs live in `configs/simulations/`.
- Conventional engine tests already enumerate request completeness and 6^6 assignment mappings. This suite reuses those enumeration methods as standalone generated evaluations rather than importing engine test files.

## Measured runtime

On the development machine used for this implementation (Node 22.20.0):

- smoke: 2.3 seconds, 1,234 executed cases including 100 simulated games, 100/100 simulations completed
- standard: 13.7 seconds, 2,137 executed cases including 1,000 simulated games, 1,000/1,000 simulations completed

These are measured results from completed runs, not estimates for stress or exhaustive profiles.
