# @literature/simulator

Offline, deterministic Literature games for the synthetic dataset. The game engine is the only authority on rules. Design: [DATA_GENERATOR.md](../../docs/DATA_GENERATOR.md).

Phase 1 covers random agents and the `replays` table only.

## Commands

From the repository root, on Node 24.11.1:

```bash
# Generate. Without --seed a new 256-bit master seed is drawn.
npm run simulate -- generate --out datasets/dev --games 100 --workers 4

# Replay every game and check the manifest.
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
  manifest.json                        versions, settings, statistics, checksums
  restricted/manifest.json             master seed
  restricted/replays/part-*.jsonl.gz   one replay per line
```

Keep `restricted/` private: replays contain every deal. The same versions, settings and seed give the same bytes for any worker count. `manifest.json` is written last, so a directory without it is incomplete.

## Folders

| Folder       | Content                       | May import                                         |
| ------------ | ----------------------------- | -------------------------------------------------- |
| `src/agents` | Policies                      | Siblings and `@literature/game-engine/client` only |
| `src/runner` | Game loop, clock, worker pool | Engine, streams, agents                            |
| `src/record` | Replay record, check, writers | Engine, streams                                    |
| `src/rng`    | Named random streams          | Node                                               |

The `agents` rule is enforced by lint. It guards against mistakes; it is not a sandbox for untrusted code.
