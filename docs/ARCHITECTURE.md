# Literature — Product and Architecture

This document covers the product scope, the system boundaries and the remaining work. Gameplay rules are in [RULES.md](RULES.md), the engine contract in [GAME_ENGINE.md](GAME_ENGINE.md), and the backend design with its confirmed product decisions in [CONVEX.md](CONVEX.md).

## Product description (approved)

Literature is an online multiplayer card game built around an original deck and table experience. Players join private rooms, play in real time, and will eventually compete against human opponents and AI agents under the same rules.

## Approved stack

| Layer     | Technology                                                         |
| --------- | ------------------------------------------------------------------ |
| Frontend  | React, TypeScript, Vite                                            |
| Backend   | Convex (queries, mutations, scheduled functions)                   |
| Accounts  | Convex Auth (Google, email and password), Resend for account email |
| Database  | Convex database                                                    |
| Real-time | Convex subscriptions                                               |
| Engine    | `@literature/game-engine`                                          |
| Tooling   | ESLint, Prettier, npm, Node.js 24                                  |
| CI        | GitHub Actions                                                     |

Convex is the **only** application backend. No separate API server, ORM, or cache layer is approved without an explicit decision.

## System boundaries

```text
┌─────────────┐     VITE_CONVEX_URL      ┌─────────────────────┐
│  React UI   │ ◄──────────────────────► │  Convex backend     │
│  (browser)  │   queries / mutations    │  + database         │
└─────────────┘                          └─────────────────────┘
       │ ./client                                   │ host API
       ▼                                            ▼
┌──────────────────────────────────────────────────────────────┐
│  @literature/game-engine                                     │
└──────────────────────────────────────────────────────────────┘
       ▲ host API                                   ▲ host API
       │                                            │
┌─────────────────────┐   dataset views   ┌─────────────────────┐
│  packages/simulator │ ────────────────► │  ml/ (Python)       │
│  offline generator  │                   │  via ml/bridge      │
└─────────────────────┘                   └─────────────────────┘
```

The bottom row is offline tooling. It is not part of the running application.

- **Frontend:** presentation, input, and authorized views of game state only. It imports only `@literature/game-engine/client`. The layout is described below.
- **Convex:** authoritative game and room state, authorization, persistence, clocks, and randomness. It calls the host engine entry.
- **Game engine:** `@literature/game-engine` is a pure, deterministic package. The host export `.` provides `initializeGame`, `applyAction`, `validateAction`, `getLegalActions`, `getPublicState`, `getPlayerObservation`, `validateInvariants`, `getCurrentDeadline`, and `isGameFinished`. The client export `./client` provides observation types and catalog utilities and does not expose `GameState` or transition functions.
- **Simulator:** `packages/simulator` generates synthetic games offline with the engine. It is not part of the runtime stack.
- **ML pipeline:** `ml/` contains the untrained model architecture and bounded training infrastructure. It drives the TypeScript engine through a local Node process, `ml/bridge/engine_server.ts`. Full training experiments and production inference remain future work and are not part of the runtime stack above. Dataset intake follows the training contract in [DATASET.md](DATASET.md) section 13.

The engine has no runtime dependencies. It does not read the wall clock, perform I/O, or generate its own randomness. Hidden cards stay in host state; clients receive allowlisted public views and each player's own hand.

## Frontend layout

| Path              | Contents                                                                                                                 |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `src/App.tsx`     | Chooses the screen from the URL, sign-in state, and room or active match; holds the two error boundaries                 |
| `src/screens/`    | Home, lobby, game, and the catch-up dialog                                                                               |
| `src/auth/`       | Email sign-in, account settings (password and email change), and the pages that emailed links open                       |
| `src/game/`       | Parts of the game screen: team sides, last play, hand, action panel, declaration form, and the action payloads they send |
| `src/components/` | Shared presentation: page layouts, cards, suit and team marks, countdown, connection notice, `ErrorBoundary`             |
| `src/hooks/`      | Presence heartbeats and the display clock                                                                                |
| `src/lib/`        | Card, event, phase, viewer, seat, clock, session, and error helpers                                                      |
| `src/index.css`   | Colors for the light and dark themes, fonts, spacing, and base elements                                                  |
| `src/App.css`     | Layout and component styles                                                                                              |

The theme follows the system setting; there is no switch in the app. Literata and Nunito load from Google Fonts in `index.html`.

There is no routing library. Only `/validate-email`, `/confirm-email-change` and `/reset-password` are separate paths. The current room ID is kept in `sessionStorage`, and a returning player's match is found through `games.activeMine`.

## Status and roadmap

### In place

- Rules specification: [RULES.md](RULES.md) version 1.2 is the authoritative ruleset.
- Game engine: `@literature/game-engine` implements the deterministic host and client package described in [GAME_ENGINE.md](GAME_ENGINE.md).
- Convex backend: accounts, private rooms, authorized gameplay, presence, catch-up and heuristic bots, following [CONVEX.md](CONVEX.md).
- React gameplay UI: sign-in, account settings, home, lobby, game and catch-up screens.
- Dataset generator: `packages/simulator`. Rating-100 production generation is implemented and needs owner approval. Mixed-difficulty generation is not ready.
- Untrained model architecture and bounded training infrastructure in `ml/`. [AI.md](AI.md) remains an unapproved draft, and training has not started.

### Later work

Trained AI opponents, neural inference, player ratings, custom art, matchmaking, and production deployment.

These items are directional placeholders, not committed deliverables:

- Spectator or replay support (TBD)
- AI opponents trained via the separate ML pipeline
- Accessibility-minded UI and responsive layout

Ranking, chat, and rematch policies belong in the relevant architecture or application specification before implementation. Deferred gameplay policies in [RULES.md](RULES.md) section 18 remain unspecified unless [CONVEX.md](CONVEX.md) confirms them.
