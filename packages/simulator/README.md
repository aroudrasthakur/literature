# @literature/simulator

Offline, deterministic Literature games for the synthetic dataset. The game engine is the only authority on rules. Design: [DATA_GENERATOR.md](../../docs/DATA_GENERATOR.md).

Phases 1 to 6 are implemented: random and heuristic agents, simulated thinking times, adaptive memory, the seven dataset tables, the actor loader, scenario mining and restricted tactical evaluation, training-view export, and resumable corpora that can be merged. The generator version is `0.6.0`. Memory rating 100 is the default.

- Tables and the training view are defined in [DATASET.md](../../docs/DATASET.md).
- Policies receive an observation without game identifiers, revision or absolute deadlines.
- Tactical estimates stay in the restricted `literature-tactical/1` sidecar.
- `export-views` writes `literature-training-view/3`. Python schema version 1 and view `/2` are refused.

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

- `--resume` needs the seed the corpus was started with. It is in the corpus's `restricted-corpus.json`.
- `corpus` ignores `--policy`, `--difficulty`, `--wait-per-mille`, `--shards` and `--transition-limit`. Set them in its `--config` file.
- `--config` is a JSON file, and unknown settings are rejected. [DATA_GENERATOR.md](../../docs/DATA_GENERATOR.md#10-configuration-and-commands) lists the settings, defaults and exit codes.
- Paths are relative to where the command is run.

The `benchmark-*.ts` files in this folder are standalone measurement scripts for the sampler, counterfactual estimates, tactical evaluation and statistics coverage. No npm script runs them.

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

`corpus` writes many such datasets, each with its own manifests:

```text
<corpus>/
  manifest.json               counts, versions, block checksums; written last
  restricted-corpus.json      master seed and full configuration
  blocks/block-00000/ ...     one complete dataset per block
```

Keep `restricted/` and `restricted-corpus.json` private: replays contain every deal. Files under `actor/` still hold every seat's private events, so give a model only what the loader returns. The same versions, settings and seed give the same bytes for any worker count. `manifest.json` is written last, so a directory without it is incomplete.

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

| Folder          | Content                                                    | May import                                                                                                     |
| --------------- | ---------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `src/agents`    | Policies and beliefs                                       | Siblings and `@literature/game-engine/client` only                                                             |
| `src/memory`    | Evidence store and forgetting                              | Siblings and `@literature/game-engine/client` only                                                             |
| `src/runner`    | Game loop, clock, worker pool, corpora, live actor session | Engine and every other folder except `src/scenarios`                                                           |
| `src/scenarios` | Mining, authored deals, branches, estimates                | Engine and the other folders                                                                                   |
| `src/record`    | Schemas, tables, splits, check, writers                    | Engine, `src/loader`, `src/runner`, legal-action helper                                                        |
| `src/loader`    | Actor inputs, training join                                | `src/record` and `src/runner`; `actor.ts` and `ego.ts` only row schemas, the client entry and `memory/view.ts` |
| `src/rng`       | Named random streams                                       | Node                                                                                                           |

The `agents`, `memory` and actor loader rules are enforced by lint. They guard against mistakes; they are not a sandbox for untrusted code.
