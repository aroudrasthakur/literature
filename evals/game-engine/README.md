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
- `tests/` handcrafted scenarios by category, and the runner's own unit tests in `tests/runner/`
- `generators/` catalog, request, declaration, voting, matrix, timer, privacy, legality, property, and simulation generators
- `helpers/` fixture construction, schema checks, and scenario execution
- `workers/` simulation worker
- `manifest.json`, `coverage-matrix.json` dataset version and rule coverage map
- `results/<run-id>/` generated run output; see [Results](#results)

The other suites are listed in [evals/README.md](../README.md). Future packages can live beside them, such as `evals/bots/` and `evals/ratings/`.

## Execute

Default profile is `standard`:

```bash
npm run eval:game-engine
npm run eval:game-engine -- --profile smoke
npm run eval:game-engine -- --profile standard
npm run eval:game-engine -- --category declarations
npm run eval:game-engine -- --category simulations
npm run eval:game-engine -- --category properties
npm run eval:game-engine -- --scenario REQ-SUCCESS-001
npm run eval:game-engine -- --seed 12345
npm run eval:game-engine -- --games 250
npm run eval:game-engine -- --fail-fast
npm run eval:game-engine -- --scenario LEG-COMPLETE-REQUESTS
npm run eval:game-engine -- --replay-failure evals/game-engine/results/<run-id>/failures.json
npm run test -w @literature/game-engine-evals
```

Other flags are `--property-cases`, `--max-transitions`, `--max-duration-ms`, `--concurrency`, `--no-persist` and `--help`. The exit code is 0 only when the run completed without failures.

`extended`, `stress`, and `exhaustive` are opt-in. Do not run the million-game profile as part of ordinary development.

Programmatic use:

```ts
import { runGameEngineEvals } from './runner.ts'

const result = await runGameEngineEvals({ profile: 'smoke' })
```

Importing the runner does not start an evaluation.

## Results

Each run writes a directory `evals/game-engine/results/<run-id>/`. Typical files:

- `summary.json`
- `report.md`
- `failures.json`
- `performance.json`
- `configuration.json`
- `coverage.json`
- `profile-coverage.json`
- `truncated-simulations.json` when a run records truncated games

Run directories, mutation reports, coverage output, and truncation traces are generated artifacts and are not committed.

## Creating scenarios

1. Choose a `fixtureRef` or an initialization setup.
2. Write the command sequence.
3. Specify expected acceptance, error codes, and assertions from the rules.
4. Do not copy expected results from the engine under test.

Normal fixtures must satisfy engine invariants. Constructed rare states are not assumed to be reachable unless they were produced by legal transitions.

## Failures and regression

A failed run records the evaluation ID, profile, seed, expected and actual results, engine commit, dataset version, ruleset version, and a reproduction command. Property failures also record the fast-check seed, shrink path, and counterexample. Simulation failures record the simulation configuration and must be replayed with the original profile so extended or stress runs keep the mixed strategy configuration.

```bash
npm run eval:game-engine -- --replay-failure evals/game-engine/results/<run-id>/failures.json
npm run eval:game-engine -- --scenario PROP-MULTI-STEP --seed <fast-check-seed> --property-cases <n>
npm run eval:game-engine -- --profile extended --scenario SIM-<seed> --games 1
```

Keep regression fixtures after a defect is fixed. Do not regenerate expected behavior to match a changed implementation.

## Simulation outcomes

Each simulated game is classified as completed, failed, truncated, cancelled, or unexecuted.

- Completed: the game reached a finished position within the transition budget.
- Failed: initialization, a rejected advertised action, a stall, a timeout failure, or an invariant violation.
- Truncated: the transition budget expired before the game finished.
- Cancelled: execution stopped because of interruption or the time budget.
- Unexecuted: the game was never started because fail-fast or an earlier stop prevented scheduling.

The default truncated-simulation policy is `fail`. A truncated game is reported separately from completed games, does not count toward the simulation completion rate, and fails the evaluation. Interrupted or partial runs cannot report full success.

`--fail-fast` stops scheduling new scenarios, generated cases, properties, replays, and simulations after the first failure. Already collected results are preserved.

## Reuse

- Convex tests can reuse the same JSON scenarios and fixture refs. They do not yet.
- Replay fixtures can later drive a PettingZoo or other headless environment.
- Simulation agents consume authorized observations only.

## Rules discrepancies

Evaluations follow RULES.md v1.2 and the approved engine interpretations.

- RULES.md 7.3 and GAME_ENGINE.md A4 both reject an empty-handed teammate as a declared owner.
- Teammate selection and endgame idle each have a 30-second deadline. Timeout recovery selects a random eligible teammate, announced as random, or initiates the lowest-numbered eligible unresolved set.
- GAME_ENGINE.md A1, A2, A3, and A5 are approved interpretations used by the engine contract.

## Coverage limits

- Convex integration, authentication, backend authorization, database operations, network disconnections, AI player strength, player ratings, neural network training and inference, and production bot behavior are out of scope for this engine suite. The backend is tested in `tests/convex/`.
- Exhaustive profiles do not enumerate the full game tree.
- AI.md is an unapproved draft and is not an evaluation requirement.
- Handcrafted JSON fixtures cover critical rule examples. Broader coverage is generated and mapped in `coverage-matrix.json` to fixture IDs, generated case IDs, and executed results.
- Replay fixtures are recorded engine trajectories used as regression baselines.
- Mutation testing reuses `packages/game-engine` and runs only when a profile sets `runMutation`.
- Smoke and standard simulate `random-legal`. Extended and larger profiles simulate `mixed`. Additional strategy configs live in `configs/simulations/`.
- Conventional engine tests already enumerate request completeness and 6^6 assignment mappings. This suite independently enumerates those spaces and compares advertised and accepted actions with a rules oracle derived from RULES.md and the approved A4 interpretation.
- Coverage matching supports exact IDs and `*` wildcards, including interior patterns such as `DEC-*-TIMEOUT`. Rule coverage is reported separately from Vitest line and branch coverage.
- Filtered, reduced, or interrupted profiles do not report complete rule coverage. The smoke profile selects critical fixtures only; those omitted fixtures are reported as intentionally excluded. Standard and extended execute the full documented in-scope fixture set. RULES.md section 15 is out of scope for this engine suite.
- Simulation evaluations use the `simulations` category. Property evaluations remain independently selectable with `--category properties`.
- Simulation agents draw choices from the full 32-bit seeded generator. Using only the generator's lowest bit previously locked declaration-heavy seats out of declaring and kept `SIM-3756` and `SIM-4557` requesting against the timeout-heavy seat until the 800-transition cap. Those two seeds now complete within the same cap. Truncation remains a separate simulation outcome if a later game still exhausts the transition budget.

## Measured runtime

On the development machine used for this implementation (Node 24.11.1), dataset version 4:

- smoke: 2.8 seconds, 1,239/1,239 executed cases, 100/100 simulations completed, completion rate 1. Smoke does not report complete rule coverage because it selects critical fixtures only. Intentionally excluded fixtures: 2. Missing: 0.
- standard: 17.4 seconds, 2,142/2,142 executed cases, 1,000/1,000 simulations completed, completion rate 1. Complete in-scope coverage: true.
- extended: the last full run before the simulator RNG fix took 72.5 minutes, with 11,141/11,143 executed cases passed, 2 failed, 0 unexecuted. Simulations: 9,998/10,000 completed, 2 truncated, 0 invariant violations, completion rate 0.9998. The truncated mixed-strategy games were `SIM-3756` and `SIM-4557`, both hitting the 800-transition budget. Truncation fails the evaluation under the default policy.
- After the simulator RNG fix, those two seeds were re-run individually and completed: `SIM-3756` in 78 transitions and `SIM-4557` in 68 transitions. The full extended profile was not re-run after that fix.

These are measured results from completed or failed runs, not estimates for stress or exhaustive profiles. The exhaustive profile was not run.
