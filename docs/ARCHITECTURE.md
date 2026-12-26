# Literature — Architecture (In Progress)

## Approved Stack

| Layer     | Technology                           |
| --------- | ------------------------------------ |
| Frontend  | React, TypeScript, Vite              |
| Backend   | Convex (queries, mutations, actions) |
| Database  | Convex database                      |
| Real-time | Convex subscriptions                 |
| Tooling   | ESLint, Prettier, npm, Node.js 24    |

Convex is the **only** application backend. No separate API server, ORM, or cache layer is approved without an explicit decision.

## System Boundaries (approved)

```text
┌─────────────┐     VITE_CONVEX_URL      ┌─────────────────────┐
│  React UI   │ ◄──────────────────────► │  Convex backend     │
│  (browser)  │   queries / mutations    │  + database         │
└─────────────┘                          └─────────────────────┘

┌─────────────────────┐                  ┌─────────────────────┐
│  Game engine        │  (future)        │  ML training        │
│  deterministic,     │                  │  separate pipeline  │
│  UI-agnostic        │                  │  (future)           │
└─────────────────────┘                  └─────────────────────┘
```

- **Frontend:** presentation, input, and authorized views of game state only.
- **Convex:** authoritative game and room state, authorization, and persistence.
- **Game engine (future):** pure logic module; same rules for humans and AI.
- **ML pipeline (future):** offline training; not part of the runtime stack above.

## Out of Scope (for initial scaffolding)

Authentication providers, schema design, game functions, and deployment automation are documented in [ROADMAP.md](ROADMAP.md) and will be added in later phases.
