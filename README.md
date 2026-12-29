# Literature

## Project Description

Literature is an in-development multiplayer card game platform with an original card deck and interface, real-time multiplayer functionality, and future reinforcement learning-based AI opponents.

## Current Status

The rules specification, the pure TypeScript game engine, and Convex multiplayer with accounts, private rooms, presence, catch-up, and heuristic bots are in place, with a React interface. `packages/simulator` generates synthetic games. An untrained Python model architecture and bounded training infrastructure live in `ml/`; training has not started. Remaining work is listed in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#status-and-roadmap).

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

The backend needs Google sign-in credentials set on the Convex deployment (see [Environment Variables](#environment-variables)).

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
npm run test:simulator
```

`npm test` runs the fast engine tests and the Convex backend tests. `npm run test:backend` runs only the backend tests.

Longer engine checks:

```bash
npm run test:extended
npm run test:stress
npm run test:mutation
npm run bench
```

Evaluations, described in [evals/README.md](evals/README.md):

```bash
npm run eval:game-engine -- --profile smoke
npm run eval:convex -- --profile smoke
npm run eval:dataset -- --profile smoke
```

Synthetic game generation, described in [packages/simulator/README.md](packages/simulator/README.md):

```bash
npm run simulate -- --help
```

ML workspace, after `npm install` at the repository root:

```bash
cd ml
uv sync
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

Format the repository:

```bash
npm run format
```

## Environment Variables

Local, in `.env.local`:

| Variable            | Purpose                                           |
| ------------------- | ------------------------------------------------- |
| `VITE_CONVEX_URL`   | Public Convex deployment URL (frontend client)    |
| `CONVEX_DEPLOYMENT` | Local or cloud deployment identifier (Convex CLI) |

On the Convex deployment, set with `npx convex env set <NAME> <value>` or in the Convex dashboard:

| Variable                    | Purpose                                                                      |
| --------------------------- | ---------------------------------------------------------------------------- |
| `AUTH_GOOGLE_CLIENT_ID`     | Google OAuth client ID (required)                                            |
| `AUTH_GOOGLE_CLIENT_SECRET` | Google OAuth client secret (required)                                        |
| `SITE_URL`                  | Frontend origin; defaults to `http://localhost:5173`                         |
| `RESEND_API_KEY`            | Resend key for account emails; without it the app offers only Google sign-in |
| `SENDER_EMAIL`              | Sender address; defaults to `onboarding@resend.dev`                          |
| `SENDER_NAME`               | Sender name; defaults to `Literature`                                        |

See [.env.example](.env.example). Never put backend secrets in `VITE_*` keys.

## Continuous Integration

GitHub Actions runs on Node 24:

- [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on pull requests and pushes to `main`. One job typechecks, lints, checks formatting, runs `npm test` and `npm run test:simulator`, the engine and dataset smoke evaluations, the extended simulation with a fresh logged seed, and the frontend build. A second job runs the Python tests. CI does not run Ruff or `eval:convex`.
- [`.github/workflows/engine-extended.yml`](.github/workflows/engine-extended.yml) runs the engine stress, mutation, and benchmark jobs daily at 06:00 UTC or on manual dispatch.

Neither workflow deploys or requires secrets.

## Project Documentation

Product and gameplay:

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — product scope, system boundaries, status and roadmap
- [docs/RULES.md](docs/RULES.md) — game rules (authoritative)
- [docs/GAME_FLOWS.md](docs/GAME_FLOWS.md) — rules flow diagrams
- [docs/GAME_ENGINE.md](docs/GAME_ENGINE.md) — engine contract
- [docs/CONVEX.md](docs/CONVEX.md) — backend specification, functions, and code layout

Synthetic data:

- [docs/DATA_GENERATOR.md](docs/DATA_GENERATOR.md) — generator design, policies, memory, production commands
- [docs/DATASET.md](docs/DATASET.md) — dataset tables, information boundary, splits, training contract
- [docs/DATASET_EVALS.md](docs/DATASET_EVALS.md) — dataset checks and release gates
- [packages/simulator/README.md](packages/simulator/README.md) — simulator commands and loaders

AI and training:

- [docs/AI.md](docs/AI.md) — AI draft, not yet approved
- [docs/AI_IMPLEMENTATION.md](docs/AI_IMPLEMENTATION.md) — implemented model architecture, limits, bridge findings
- [docs/TRAINING.md](docs/TRAINING.md) — approved data use, and an unapproved training design draft
- [ml/README.md](ml/README.md) — ML setup, tests, and training runner
- [ml/OBSERVABILITY.md](ml/OBSERVABILITY.md) — training logs, metrics, Weights & Biases
- [ml/TRAINING_FOLLOW_UPS.md](ml/TRAINING_FOLLOW_UPS.md) — open training issues

Evaluation and history:

- [evals/README.md](evals/README.md) — evaluation suites
- [evals/game-engine/README.md](evals/game-engine/README.md) — standalone engine evaluation
- [benchmark/README.md](benchmark/README.md) — measured results and decisions, Phases 3 to 6

[AGENTS.md](AGENTS.md) has the agent and contributor guidelines.
