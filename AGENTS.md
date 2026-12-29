## Project Overview

Literature is an original online multiplayer card game application that supports human players, heuristic bots, private multiplayer rooms, and player accounts. Trained AI agents are planned.

## Architecture

- React and TypeScript provide the frontend.
- Convex is the authoritative application backend and database.
- Game logic lives in the independent, deterministic `@literature/game-engine` package.
- The machine learning pipeline is developed separately in `ml/`.
- Do not introduce additional backend frameworks without explicit approval.

## Development Standards

- Use strict TypeScript.
- Prefer clear, modular and maintainable implementations.
- Avoid unnecessary abstractions.
- Do not duplicate business logic.
- Prefer explicit types over any.
- Keep presentation and application logic separate.
- Use descriptive names for functions, components and variables.
- Do not introduce dependencies without justification.
- Do not manually modify generated files.

## Game Development Rules

- [docs/RULES.md](docs/RULES.md) is the authoritative source of game rules.
- [docs/GAME_ENGINE.md](docs/GAME_ENGINE.md) is the engine contract.
- [docs/GAME_FLOWS.md](docs/GAME_FLOWS.md) is the visual companion to the rules.
- [docs/CONVEX.md](docs/CONVEX.md) is the backend specification. Convex gameplay is implemented for multiplayer rooms, presence, catch-up, and heuristic bots.
- Never invent or assume unspecified game mechanics.
- The backend must be authoritative for gameplay state.
- The frontend must never receive unauthorized hidden card information.
- Human and AI players must follow the same game rules.
- Gameplay logic must remain independent of UI components.

## Security

- Never commit secrets.
- Validate backend inputs.
- Enforce authorization on the backend.
- Never trust client-supplied game state.
- Never expose private game information to unauthorized players.

## Agent Workflow

Before implementing a feature:

1. Read AGENTS.md and relevant project documentation.
2. Inspect the existing code.
3. Identify the intended scope.
4. Request clarification for unresolved architectural or gameplay decisions.
5. Implement only the requested functionality.
6. Run relevant validation commands.
7. Report changed files, verification results and remaining limitations.

Do not commit, push, deploy, or modify production resources without explicit authorization.

<!-- BEGIN:convex-agent-rules -->

## This is NOT the Convex you know

<!-- prettier-ignore -->
This version of Convex may differ from your training data: APIs, conventions and
recommended components may all have changed. Before writing any Convex code,
read `node_modules/convex/docs/what-to-use-when.md` first, then the relevant
guide in `node_modules/convex/docs/`. They match the installed version.

<!-- prettier-ignore -->
If your user has no Convex account, `npx convex dev` runs a backend on this
machine only. To put the app online without an account, follow
`node_modules/convex/docs/auth.md`.

`npx convex dev` adds this block back if it's removed, so commit it with your
work.

<!-- To turn this off, run npx convex ai-files disable. -->
<!-- END:convex-agent-rules -->
