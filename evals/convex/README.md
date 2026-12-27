# Convex backend evaluations

These evaluations reuse the backend test suite in `tests/convex/`. They do not
duplicate assertions.

## Profiles

- **smoke**: session ownership, catch-up acknowledgments, and room start.
- **standard**: the full `tests/convex` suite.
- **extended**: the standard suite plus game-engine extended checks.

## Entry point

```bash
npm run eval:convex -- --profile smoke
npm run eval:convex -- --profile standard
```

Reports are written to `evals/convex/results/` as JSON and Markdown when the
runner is invoked. Deterministic seeds are owned by the game engine; Convex
tests use the stored random tape for replay checks.

Cloud smoke tests against a development deployment are separate and must stay
within the documented call and match budgets.
