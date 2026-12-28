# Phase 6 baseline

Captured before implementation.

- Commit: `8a2a4d83b9692aa2c78b0cbf532ec22f8ec5b323` on `main`
- Node: 24.11.1
- Python: 3.12.3 (`ml/.venv`)
- Generator: `0.4.1`
- Dataset schema: `literature-dataset/2`
- Training view at baseline: `literature-training-view/2`
- Memory: `symbolic-v1.1`
- Belief provider: `symbolic/1.1`
- Streams: `literature-rng/v1`
- Ruleset: `literature-6p-v1.1` version `1.2`

## Tests

- Python: 166 passed
- Game engine: 218 passed
- Backend: 36 passed on rerun after a rate-limit failure
- Simulator: 209 passed
- Dataset evals: 15 passed

## Known gaps at baseline

- No generation resume or game-index offset
- `export-views` buffers the whole file and omits policy metadata
- Python loads whole files and can reshuffle stored splits
- Live inference uses a different encoder and Python memory
- Truncation reason is only `transition_limit`
- CI has no Python job
