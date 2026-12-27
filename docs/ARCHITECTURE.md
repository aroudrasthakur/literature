# Literature — Architecture

## Approved Stack

| Layer     | Technology                           |
| --------- | ------------------------------------ |
| Frontend  | React, TypeScript, Vite              |
| Backend   | Convex (queries, mutations, actions) |
| Database  | Convex database                      |
| Real-time | Convex subscriptions                 |
| Engine    | `@literature/game-engine`            |
| Tooling   | ESLint, Prettier, npm, Node.js 24    |
| CI        | GitHub Actions                       |

Convex is the **only** application backend. No separate API server, ORM, or cache layer is approved without an explicit decision.

## System Boundaries

```text
┌─────────────┐     VITE_CONVEX_URL      ┌─────────────────────┐
│  React UI   │ ◄──────────────────────► │  Convex backend     │
│  (browser)  │   queries / mutations    │  + database         │
└─────────────┘                          └─────────────────────┘
         │                                         │
         │ authorized observations                 │ host API
         ▼                                         ▼
┌─────────────────────┐                  ┌─────────────────────┐
│  @literature/       │                  │  ML training        │
│  game-engine        │                  │  separate pipeline  │
│  host + client      │                  │  (future)           │
└─────────────────────┘                  └─────────────────────┘
```

- **Frontend:** presentation, input, and authorized views of game state only. It may import `@literature/game-engine/client`.
- **Convex:** authoritative game and room state, authorization, persistence, clocks, and randomness. It will call the host engine entry.
- **Game engine:** `@literature/game-engine` is a pure, deterministic package. The host export `.` provides `initializeGame`, `applyAction`, `validateAction`, `getLegalActions`, `getPublicState`, `getPlayerObservation`, `validateInvariants`, `getCurrentDeadline`, and `isGameFinished`. The client export `./client` provides observation types and catalog utilities and does not expose `GameState` or transition functions.
- **ML pipeline:** `ml/` contains the untrained model architecture and bounded training infrastructure. Bulk dataset generation, full training experiments, and production inference remain future work and are not part of the runtime stack above. Dataset intake follows [DATASET_CONTRACT.md](DATASET_CONTRACT.md).

The engine has no runtime dependencies. It does not read the wall clock, perform I/O, or generate its own randomness. Hidden cards stay in host state; clients receive allowlisted public views and each player's own hand.

## Continuous integration

GitHub Actions runs on Node 24:

- `.github/workflows/ci.yml` typechecks, lints, checks formatting, runs the fast engine suite, the extended simulation with a fresh logged seed, and the frontend build.
- `.github/workflows/engine-extended.yml` runs stress, mutation, and benchmark jobs on a schedule or manual dispatch.

Neither workflow deploys or requires secrets.

## Out of Scope (current)

Authentication providers, schema design, Convex game functions, rooms, and deployment automation remain later work. Gameplay rules are in [RULES.md](RULES.md). Engine contracts are in [GAME_ENGINE.md](GAME_ENGINE.md). Backend design is in [CONVEX.md](CONVEX.md). Remaining work is in [ROADMAP.md](ROADMAP.md).
