# Literature — Application

## Product Description (approved)

Literature is an online multiplayer card game built around an original deck and table experience. Players join private rooms, play in real time, and will eventually compete against human opponents and AI agents under the same rules.

## Current Scope

**In place:** repository scaffolding, React frontend shell, Convex as the backend platform, the rules specification, and the pure TypeScript game engine package.

**Not implemented:** multiplayer gameplay, rooms, matchmaking, accounts, AI opponents, or custom art.

Confirmed backend product decisions are recorded in [CONVEX.md](CONVEX.md). Gameplay rules are in [RULES.md](RULES.md). The engine contract is in [GAME_ENGINE.md](GAME_ENGINE.md). Remaining work is listed in [ROADMAP.md](ROADMAP.md).

## Proposed Feature Scope (future)

These items are directional placeholders, not committed deliverables:

- Private multiplayer rooms with shareable invites
- Player accounts and authentication
- Real-time game state synchronized through Convex
- Spectator or replay support (TBD)
- AI opponents trained via a separate ML pipeline
- Accessibility-minded UI and responsive layout

Disconnect, ranking, chat, and rematch policies belong in the relevant architecture or application specification before implementation.
