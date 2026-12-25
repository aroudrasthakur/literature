# Literature

## Project Description

Literature is an in-development multiplayer card game platform with an original card deck and interface, real-time multiplayer functionality, and future reinforcement learning-based AI opponents.

## Current Status

Project infrastructure and development environment setup only. Gameplay, rooms, authentication and AI have not been implemented.

## Technology Stack

- **Frontend:** React, TypeScript, Vite
- **Backend & database:** [Convex](https://www.convex.dev/)
- **Linting:** ESLint (`typescript-eslint`, React Hooks)
- **Formatting:** Prettier
- **Package manager:** npm
- **Runtime:** Node.js 24 LTS

## Prerequisites

- Node.js 24 LTS
- npm
- Git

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

## Project Documentation

- [docs/APP.md](docs/APP.md) — product scope
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — system boundaries
- [docs/RULES.md](docs/RULES.md) — game rules (pending)
- [docs/ROADMAP.md](docs/ROADMAP.md) — development phases
- [AGENTS.md](AGENTS.md) — agent and contributor guidelines
