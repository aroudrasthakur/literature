# Phase 6 final cleanup execution log

## Baseline

- `main` at `20e712b`, clean.
- Remaining gaps recorded in `baseline.md`.

## Implementation

- Generator bumped to `0.6.0`.
- Corpus generation accepts `--games` or `--player-actions`.
- Split isolation now covers team swaps, related deals, blocks, shards and multiple corpora.
- Imitation eligibility is recomputed per decision and excludes forced, random, privileged and unknown-version actions.
- Recovery, target, isolation and eligibility tests added.

## Verification

- Targeted cleanup tests passed.
- Engine 218, backend 36, simulator 236, dataset evals 15, Python 184.
- Typecheck, ESLint, Prettier, Ruff check and Ruff format passed.
- Dataset smoke evaluation passed in 587.7 s. Extended tactical workload `not_run`.
- Dataset standard evaluation passed in 3037.1 s. Extended tactical workload `not_run`.
- CLI probe at `C:\Users\aroud\literature-phase6-cleanup\cli-probe` generated, resumed, verified, exported and validated 228 player-action records.
- Production 2-million-record generation was not executed. No model was trained.

## Notes

- PowerShell `Tee-Object` first wrote measurement JSON as UTF-16. Those files were rewritten as UTF-8 before the format check.
- Existing Phase 6 pilot views still carry the old imitation flags. Canonical pilot blocks remain usable. Re-export views before training.
