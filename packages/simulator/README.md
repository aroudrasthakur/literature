# @literature/simulator

Offline, deterministic Literature games for the synthetic dataset. The game engine is the only authority on rules. Design: [DATA_GENERATOR.md](../../docs/DATA_GENERATOR.md).

Phases 1 to 5 cover random and heuristic agents, simulated thinking times, adaptive memory, all seven dataset tables, the actor loader, scenario mining, information-set sampling and restricted tactical evaluation. The tables are defined in [DATASET.md](../../docs/DATASET.md). Default generation stays at memory rating 100. The generator version is `0.6.0`. Policies receive a sanitized observation without game identifiers, revision or absolute deadlines. Tactical estimates use `clustered-paired/1` and stay in the restricted `literature-tactical/1` sidecar. `loadTrainingViews` reconstructs `literature-training-view/3` from `literature-dataset/2` and refuses a silent conversion to Python schema version 1 or view `/2`. `export-views` writes that training view as JSONL or gzip parts for Python intake. `corpus` writes independent verified blocks and can resume. Resume checks the full restricted generation configuration. Merge and export write portable relative paths and refuse a completed manifest until validation succeeds.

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

# One policy in every seat, instead of the default mix.
npm run simulate -- generate --out datasets/random --games 100 --policy random-legal

# A fixed memory rating. The default is 100, which keeps every authorized event.
npm run simulate -- generate --out datasets/forgetful --games 100 --difficulty 40

# Reach more deadlines: a seat waits 100 times in 1,000 decisions.
npm run simulate -- generate --out datasets/slow --games 100 --wait-per-mille 100

# How the games went, overall and for each policy.
npm run simulate -- stats --in datasets/dev

# Export literature-training-view/3 JSONL for Python training intake.
npm run simulate -- export-views --in datasets/dev --out datasets/dev/views.jsonl --split train

# Write a resumable production corpus outside the repository.
npm run simulate -- corpus --out C:\literature-production\pc1 --player-actions 400000 --block-size 250 --workers 4 --corpus literature-prod-pc1 --seed <64 hex>
npm run simulate -- corpus --out C:\literature-production\pc2 --player-actions 600000 --block-size 250 --workers 8 --corpus literature-prod-pc2 --seed <64 hex>
npm run simulate -- corpus --out C:\literature-production\pc1 --player-actions 400000 --block-size 250 --workers 4 --corpus literature-prod-pc1 --seed <64 hex> --resume
npm run simulate -- corpus-status --in C:\literature-production\pc1
npm run simulate -- corpus-verify --in C:\literature-production\pc1 --workers 2
npm run simulate -- corpus-stats --in C:\literature-production\pc1
npm run simulate -- corpus-verify --in C:\literature-production\pc2 --workers 2
npm run simulate -- corpus-merge --out C:\literature-production\merged --workers 2 C:\literature-production\pc1 C:\literature-production\pc2
npm run simulate -- corpus-verify --in C:\literature-production\merged --workers 2
npm run simulate -- export-views --in C:\literature-production\merged --out C:\literature-production\merged-views --split all
npm run simulate -- merge-views --out C:\literature-production\combined-views C:\literature-production\pc1-views C:\literature-production\pc2-views

# Tests and dataset evaluations.
npm run test:simulator
npm run eval:dataset -- --profile smoke
npm run eval:dataset -- --profile standard
```

Resume requires the same commit that generated the corpus. Verify, merge and export may also read the documented compatible generator hashes. [DATA_GENERATOR.md](../../docs/DATA_GENERATOR.md#use-one-commit-from-generation-to-export) explains this, the allowed merge layout and how to export the older pilot.

Settings can also come from a JSON file with `--config`; unknown settings are rejected. Paths are relative to where the command is run.

## Output

```text
<out>/
  manifest.json               versions, settings, statistics, checksums
  actor/public_events/        one row per transition
  actor/seat_events/          each seat's private events
  actor/actor_inputs/         one row per decision
  restricted/manifest.json    master seed, split salt, policies, roster mix
  restricted/replays/         the source of every other table
  restricted/behavior/        every turn: actions, waits, missed turns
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
- `tactical_holdout` games are never returned, even if that split is requested.
- Tactical estimates are not actor features.
- `loadTrainingViews` reads the same authorized actor inputs and keeps targets separate.
- Unsupported dataset schema versions are rejected. Version 1 is not accepted as a substitute for `/2`.
- Waits are returned only with `includeWaits`, and have no target action.
- `targets.outcome` is `censored` for a truncated game.
- `loadActorInputs` reads the `actor/` folder alone.

## Folders

| Folder       | Content                                 | May import                                                               |
| ------------ | --------------------------------------- | ------------------------------------------------------------------------ |
| `src/agents` | Policies                                | Siblings and `@literature/game-engine/client` only                       |
| `src/runner` | Game loop, clock, worker pool           | Engine, streams, agents                                                  |
| `src/record` | Schemas, tables, splits, check, writers | Engine, streams, loader, legal-action helper                             |
| `src/loader` | Actor inputs, training join             | Row schemas; `actor.ts` and `ego.ts` also the client entry, nothing else |
| `src/rng`    | Named random streams                    | Node                                                                     |

The `agents` and actor loader rules are enforced by lint. They guard against mistakes; they are not a sandbox for untrusted code.
