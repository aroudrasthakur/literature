# Training follow-ups

Open issues, updated on 2026-12-28 after merging the portable dataset work from `feat/address-p6-gaps`. Priority 1 items block full-pilot or production training.

## Priority 1

1. **The pilot views must be exported again.** The loader now recomputes the eligibility flags and refuses exports made before generator `0.6.0`. Use commit `86f32ce` and the steps in [DATA_GENERATOR.md](../docs/DATA_GENERATOR.md#export-the-pilot-again), because later commits refuse the pilot's generator version. No game is regenerated. The [benchmark history](../benchmark/README.md#82-corrected-imitation-count) expects 91,660 imitation records instead of 96,344.
2. **Training holds every record in memory.** At about 88 KB each on synthetic records with an average history, the pilot's train and validation records need 12 GB or more, and the laptop has 16 GB. The planned 1 million production records would need roughly 80 GB. `StreamingTrainingViews` exists but the runner does not use it, and it does not filter by eligibility.
3. **Reading is slow.** The loader handled about 420 records per second on the laptop, so one pass over 1 million records takes about 40 minutes. The added checksum and path checks cost about 3%. The runner makes two passes when training and validation come from the same export.
4. **The loss is computed card by card in Python.** `masked_ownership_loss` reads values back from the GPU for every card. A step with batches of 8 took 446 ms on the RTX 3050 Ti and 180 ms on the CPU. At that rate an epoch of 124,166 records takes about 2 hours on the GPU. A vectorized version must give the same loss, which `test_loss_is_the_mean_over_unknown_cards` checks.
5. **Supervised training saves nothing until it ends.** An interruption loses all weights, and so does the stop on a nonfinite loss. It needs a save after each epoch, and `logger.checkpoint` is ready to record it. The README describes resuming by epoch, which works only from a finished run.
6. **Batches are never shuffled in supervised training.** Consecutive records come from the same game. This affects the result, not only the speed. It was left alone because it changes every supervised run.
7. **There is no record limit.** The planned tests with 256 and 10,000 records need a setting or prepared files. The runner also cannot validate on its own training records, as an overfitting test would.
8. **The pilot's generation seed is public in Git.** See below.

## Priority 2

9. **There is no symbolic baseline** for training views. The uniform baseline ignores requests, so beating it is a low bar.
10. **The model does not see all the evidence it is given.** The encoder drops the cards of `initial_hand`, and the assignments of `own_declaration` and `declaration_result`. Changing this changes the model input.
11. **Nothing evaluates on the test split.** `load_supervised_jsonl(path, "test")` loads it, but there is no command for a final measurement.
12. **With `allowOverwrite` off, a rerun fails only after training,** when it saves `supervised.pt`.
13. **Imitation validates once, after the last epoch,** so it has no validation curve or early stopping.
14. **Approved imitation policies are listed twice.** Python holds fixed policy IDs that include a settings hash. After a change to a heuristic's settings, update `APPROVED_IMITATION_POLICIES` and `contracts/imitation-eligibility.json`, or its records are refused.

The blockers for MAPPO are listed in the [benchmark history](../benchmark/README.md#23-mappo-blockers).

## Priority 3

15. Checkpoints made from a view directory have no dataset checksum. The run metadata does have a fingerprint.
16. The uniform baseline is recomputed after every epoch although it cannot change.
17. `wallClockSeconds`, `maxUpdates` and `memoryLimitMb` have no effect on supervised training.
18. CI does not run `ruff`, which now passes.
19. W&B sweeps, alerts and a weights-only artifact export are not implemented.

## Generation seeds in Git

`docs/DATASET.md` keeps master seeds in the restricted manifest. These files, committed in `20e712b` and pushed to `main`, contain one anyway. The repository page opens without signing in, so treat them as public:

| Seed                    | Files in `benchmark/phase-6/`                                                                                    |
| ----------------------- | ---------------------------------------------------------------------------------------------------------------- |
| 1,000-game pilot        | `pilot-1000.json`, and `execution-log.md` in Git history                                                         |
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
