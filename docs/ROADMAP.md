# Literature — Roadmap

## Complete

- Rules specification: [RULES.md](RULES.md) version 1.1 is the authoritative ruleset.
- Game engine: `@literature/game-engine` implements the deterministic host and client package described in [GAME_ENGINE.md](GAME_ENGINE.md).
- Application shell: React, Vite, and Convex scaffolding are in place. Gameplay UI is not implemented.

## Next

- Convex backend, rooms, authentication, and authorized gameplay, following [CONVEX.md](CONVEX.md).
- React gameplay UI.
- AI agents and the separate machine-learning pipeline. The untrained model architecture is in `ml/`; [AI.md](AI.md) remains an unapproved draft, and training has not started.
- Rating-100 production dataset generation is implemented and still needs owner approval. Mixed-difficulty generation is not ready.

Deferred gameplay policies in [RULES.md](RULES.md) section 18 remain unspecified and unimplemented.
