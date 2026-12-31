# Literature AI evaluation

Independent evaluation and fixture checks for the training infrastructure.

Supported evaluation modes are `vs_random`, `vs_heuristic`, `vs_historical`, and `mixed`. [TRAINING_PIPELINE.md](../../ml/TRAINING_PIPELINE.md#gameplay-evaluation) explains the opponents and the figures. Win rates are attributed to the evaluated policy, and truncated matches are excluded from completed-game win rates.

## Entry point

From `ml/`:

```bash
uv run python -m literature_ai.training.evaluation_runner --profile smoke --output ../evals/ai/results/smoke
```

Profiles:

- `smoke`: one deal, played from both sides
- `standard`: 100 deals, 200 games for each opponent
- `extended`: 500 deals, 1,000 games for each opponent

Generated results stay out of version control.

## Fixtures

Handwritten contract fixtures live in `fixtures/`. They follow dataset schema version 1 and do not replace the upcoming production dataset.
