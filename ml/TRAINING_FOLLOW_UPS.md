# Training follow-ups

Open issues, updated on 2026-12-28 after the training speed work on `feat/ml-training-optimization`. Priority 1 items block full-pilot or production training.

## Priority 1

1. **The pilot views must be exported again.** The loader now recomputes the eligibility flags and refuses exports made before generator `0.6.0`. Use commit `86f32ce` and the steps in [DATA_GENERATOR.md](../docs/DATA_GENERATOR.md#export-the-pilot-again), because later commits refuse the pilot's generator version. No game is regenerated. [readiness.md](../benchmark/phase-6/final-cleanup/readiness.md) expects 91,660 imitation records instead of 96,344.
2. **The pilot's generation seed is public in Git.** See below.

## Priority 2

3. **There is no symbolic baseline** for training views. The uniform baseline ignores requests, so beating it is a low bar.
4. **The model does not see all the evidence it is given.** The encoder drops the cards of `initial_hand`, and the assignments of `own_declaration` and `declaration_result`. Changing this changes the model input.
5. **Nothing evaluates on the test split.** `load_supervised_jsonl(path, "test")` loads it, but there is no command for a final measurement.
6. **Imitation validates once, after the last epoch,** so it has no validation curve or early stopping.
7. **Imitation scores one record at a time.** It takes about 8 ms per record on the GPU, or 13 minutes per epoch for 91,660 demonstrations. Batching the actor would be the next large gain.
8. **MAPPO can delete checkpoints of other stages.** `prune_checkpoints` removes the oldest `.pt` files in `checkpointDir`, whatever wrote them. Give every stage its own folder.
9. **Approved imitation policies are listed twice.** Python holds fixed policy IDs that include a settings hash. After a change to a heuristic's settings, update `APPROVED_IMITATION_POLICIES` and `contracts/imitation-eligibility.json`, or its records are refused.

The blockers for MAPPO are listed in [readiness.md](../benchmark/phase-6/final-cleanup/readiness.md).

## Priority 3

10. `wallClockSeconds`, `maxUpdates` and `memoryLimitMb` have no effect on supervised training.
11. CI does not run `ruff`, which now passes.
12. The run log keeps all its rows in memory until the run ends. At one row per 10 steps this is small, but it grows with the run.
13. The runner cannot validate on its own training records. For an overfitting test, read `train/epoch_loss`.
14. W&B sweeps, alerts and a weights-only artifact export are not implemented.

## Generation seeds in Git

`docs/DATASET.md` keeps master seeds in the restricted manifest. These files, committed in `20e712b` and pushed to `main`, contain one anyway. The repository page opens without signing in, so treat them as public:

| Seed                    | Files in `benchmark/phase-6/`                                                                                    |
| ----------------------- | ---------------------------------------------------------------------------------------------------------------- |
| 1,000-game pilot        | `pilot-1000.json`, `execution-log.md`                                                                            |
| Probes and pacing tests | `probe-10.json`, `probe-100.json`, `pacing-experiment.json`, `pacing-experiment.ts`, `pacing-rating100-check.ts` |

With the generator and its configuration, the pilot seed reproduces every deal, including those of the test split. It does not reach the model: training views do not contain it, and a record that did would be refused. Git history was not changed, and removing the values now would not undo the exposure. Suggested handling:

- Do not use the pilot's test split for a published or competitive result.
- Draw a new, private seed for the production dataset, and do not write it in reports.
- The all-zero and counting seeds in `benchmark/phase-5-stage-5.5-pilot.json` and `evals/dataset/fixtures` are test values and harmless.

## Fixed on 2026-12-28

- **Dataset commands:** a refused `corpus-merge` deleting the manifest of its output folder; merge and export clearing `<output>.tmp` or a filled output folder without checking for a dataset; a failed resume deleting the manifest and damaged blocks too early; older corpora crashing the export; merges that Python could not read; damaged files raising raw decompression or text errors.
- **Training:** imitation ignoring the stored split; the baseline counting the player's own seat, and its calibration error; the constant constraint violation rate; supervised training continuing after a nonfinite loss; the auxiliary ownership loss failing on every rollout; records without unknown cards stopping a run; imitation checking for overlap only after training; live game IDs containing the deal seed.
- **Data intake, on `main`:** duplicates across blocks; games and deal groups that cross splits in nested datasets; stale eligibility flags; the remaining `ruff` errors.
- **After the merge:** W&B gave different multi-block datasets the same fingerprint, because their top manifest holds no checksums; a record that is not natural play was refused when it was validated a second time.
- **Training speed and memory:** the ownership loss is computed for a whole batch at once; records are streamed instead of held in memory, and read faster; supervised batches are shuffled; training and validation have record limits; supervised and imitation training save after every epoch and resume exactly; existing results stop a run before it starts; checkpoints store the fingerprints of their data. [README.md](README.md#speed-and-memory) has the measurements.
