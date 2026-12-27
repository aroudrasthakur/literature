# Literature AI evaluation

Independent evaluation and fixture checks for the training infrastructure.

These profiles measure contracts, legality, and bounded match execution. They do not measure production playing strength.

Supported evaluation modes are `vs_random`, `vs_historical`, and `mixed`. Mode `vs_heuristic` is unavailable until heuristic agents exist in this repository. Win rates are attributed to the evaluated policy, and truncated matches are excluded from completed-game win rates.

## Entry point

From `ml/`:

```bash
uv run python -m literature_ai.training.evaluation_runner --profile smoke --output ../evals/ai/results/smoke
```

Profiles:

- `smoke`: fast correctness checks
- `standard`: broader deterministic coverage
- `extended`: more seeds and longer matches

Generated results stay out of version control.

## Fixtures

Handwritten contract fixtures live in `fixtures/`. They follow dataset schema version 1 and do not replace the upcoming production dataset.
