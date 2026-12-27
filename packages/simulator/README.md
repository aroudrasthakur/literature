# @literature/simulator

Offline, deterministic Literature games for the synthetic dataset. The game engine is the only authority on rules. Design: [DATA_GENERATOR.md](../../docs/DATA_GENERATOR.md).

Phases 1 and 2 cover random agents, all seven dataset tables, and the actor loader. The tables are defined in [DATASET.md](../../docs/DATASET.md).

## Commands

From the repository root, on Node 24.11.1:

```bash
# Generate. Without --seed a new 256-bit master seed is drawn.
npm run simulate -- generate --out datasets/dev --games 100 --workers 4

# Check everything: replay each game, rebuild and compare each table,
# validate each row, load each actor input, and check the splits.
npm run simulate -- replay --in datasets/dev

# One game only.
npm run simulate -- replay --in datasets/dev --game <gameId>

# Reach deadline transitions: each decision is skipped 30 times in 1,000.
npm run simulate -- generate --out datasets/idle --games 100 --idle-per-mille 30

# Tests and dataset evaluations.
npm run test:simulator
npm run eval:dataset -- --profile smoke
npm run eval:dataset -- --profile standard
```

Settings can also come from a JSON file with `--config`; unknown settings are rejected. Paths are relative to where the command is run.

## Output

```text
<out>/
  manifest.json               versions, settings, statistics, checksums
  actor/public_events/        one row per transition
  actor/seat_events/          each seat's private events
  actor/actor_inputs/         one row per decision
  restricted/manifest.json    master seed, split salt, policies
  restricted/replays/         the source of every other table
  restricted/behavior/        chosen actions
  restricted/labels/          true card owners
  restricted/games/           split, roster, score events, outcome
```

Keep `restricted/` private: replays contain every deal. Files under `actor/` still hold every seat's private events, so give a model only what the loader returns. The same versions, settings and seed give the same bytes for any worker count. `manifest.json` is written last, so a directory without it is incomplete.

## Loading

```ts
import { loadTrainingExamples } from '@literature/simulator'

for await (const { input, targets } of loadTrainingExamples(directory, {
  split: 'train',
})) {
  // `input` is all the actor may see. `targets` is for the loss only.
}
```

- Seats are relative: 0 is the acting seat, and 1 to 5 follow in table order.
- Only natural games are returned unless `provenance` says otherwise.
- Decisions made with privileged information are never returned.
- `targets.outcome` is `censored` for a truncated game.
- `loadActorInputs` reads the `actor/` folder alone.

## Folders

| Folder       | Content                                 | May import                                                               |
| ------------ | --------------------------------------- | ------------------------------------------------------------------------ |
| `src/agents` | Policies                                | Siblings and `@literature/game-engine/client` only                       |
| `src/runner` | Game loop, clock, worker pool           | Engine, streams, agents                                                  |
| `src/record` | Schemas, tables, splits, check, writers | Engine, streams, loader                                                  |
| `src/loader` | Actor inputs, training join             | Row schemas; `actor.ts` and `ego.ts` also the client entry, nothing else |
| `src/rng`    | Named random streams                    | Node                                                                     |

The `agents` and actor loader rules are enforced by lint. They guard against mistakes; they are not a sandbox for untrusted code.
