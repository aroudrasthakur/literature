# Literature

## Project Description

Literature is an in-development multiplayer card game platform with an original card deck and interface, real-time multiplayer functionality, and future reinforcement learning-based AI opponents.

## Current Status

The rules specification and the pure TypeScript game engine package are in place. An untrained Python model architecture lives in `ml/`. Rooms, authentication, Convex gameplay, dataset generation, and model training have not been implemented.

## Technology Stack

- **Frontend:** React, TypeScript, Vite
- **Backend & database:** [Convex](https://www.convex.dev/)
- **Game engine:** `@literature/game-engine` workspace package
- **Untrained AI architecture:** Python 3.12, uv, PyTorch CPU (`ml/`)
- **Linting:** ESLint (`typescript-eslint`, React Hooks)
- **Formatting:** Prettier
- **Package manager:** npm
- **Runtime:** Node.js 24 LTS

## Prerequisites

- Node.js 24 LTS (`>=24`; `.nvmrc` and `.node-version` pin 24.11.1)
- npm
- Git
- Python 3.12 and [uv](https://docs.astral.sh/uv/) for the ML workspace

## Installation

```bash
npm install
```

## Running Locally

Terminal 1 — Convex backend:

```bash
npm run dev:backend
```

Terminal 2 — Vite frontend:

```bash
npm run dev
```

The Convex CLI writes deployment settings to `.env.local` on first run (`npx convex dev` or `npm run dev:backend`). Copy [.env.example](.env.example) for the variable names; do not commit `.env.local`.

## Validation

```bash
npm run build
npm run lint
npm run typecheck
npm run format:check
npm test
npm run test:extended
npm run test:stress
npm run test:mutation
npm run bench
npm run eval:game-engine -- --profile smoke
```

Untrained model architecture:

```bash
cd ml
uv sync
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

Engine-only commands:

```bash
npm run test -w @literature/game-engine
npm run test:extended -w @literature/game-engine
npm run test:stress -w @literature/game-engine
npm run test:mutation -w @literature/game-engine
npm run bench -w @literature/game-engine
```

Format the repository:

```bash
npm run format
```

## Environment Variables

| Variable            | Purpose                                           |
| ------------------- | ------------------------------------------------- |
| `VITE_CONVEX_URL`   | Public Convex deployment URL (frontend client)    |
| `CONVEX_DEPLOYMENT` | Local or cloud deployment identifier (Convex CLI) |

See [.env.example](.env.example). Private backend secrets belong in Convex environment variables, not `VITE_*` keys.

## Continuous Integration

GitHub Actions runs on Node 24:

- [`.github/workflows/ci.yml`](.github/workflows/ci.yml) typechecks, lints, checks formatting, runs the fast engine suite, the extended simulation, and the frontend build.
- [`.github/workflows/engine-extended.yml`](.github/workflows/engine-extended.yml) runs stress, mutation, and benchmark jobs on a schedule or manual dispatch.

Neither workflow deploys or requires secrets.

## Project Documentation

- [docs/APP.md](docs/APP.md) — product scope
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — system boundaries
- [docs/RULES.md](docs/RULES.md) — game rules
- [docs/GAME_ENGINE.md](docs/GAME_ENGINE.md) — engine contract
- [docs/GAME_FLOWS.md](docs/GAME_FLOWS.md) — rules flow diagrams
- [docs/CONVEX.md](docs/CONVEX.md) — backend specification
- [docs/AI.md](docs/AI.md) — AI draft, not yet approved
- [docs/ROADMAP.md](docs/ROADMAP.md) — rules, engine, and remaining work
- [evals/game-engine/README.md](evals/game-engine/README.md) — standalone engine evaluation
- [evals/models/README.md](evals/models/README.md) — untrained model contract fixtures
- [docs/AI_IMPLEMENTATION.md](docs/AI_IMPLEMENTATION.md) — implemented model architecture and limits
- [AGENTS.md](AGENTS.md) — agent and contributor guidelines
