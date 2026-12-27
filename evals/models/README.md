# Model contract evaluation

Deterministic fixtures for the untrained Literature AI architecture.

These cases check contracts, deduction, memory, and feature reconstruction. They do not measure learned playing strength.

## Layout

- `fixtures/` handwritten JSON scenarios
- `tests/` pytest loaders that execute the fixtures through `ml/`

## Execute

```bash
cd ml
uv run pytest ../evals/models/tests
```
