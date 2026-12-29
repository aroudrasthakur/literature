# Training follow-ups

Open issues, updated on 2026-12-28 after the training correctness work. Priority 1 items block full-pilot training.

## Priority 1

1. **Loading the pilot needs too much memory.** The runner turns every record into Python objects. At about 88 KB each on synthetic records with an average history, the pilot's train and validation records need 12 GB or more, and the laptop has 16 GB. Each record is also parsed about three times. `StreamingTrainingViews` exists but the runner does not use it.
2. **The loss is computed card by card in Python.** `masked_ownership_loss` reads values back from the GPU for every card. A step with batches of 8 took 446 ms on the RTX 3050 Ti and 180 ms on the CPU. At that rate an epoch of 124,166 records takes about 2 hours on the GPU. A vectorized version must give the same loss, which `test_loss_is_the_mean_over_unknown_cards` checks.
3. **Supervised training saves nothing until it ends.** An interruption loses all weights, and so does the stop on a nonfinite loss. It needs a save after each epoch, and `logger.checkpoint` is ready to record it. The README describes resuming by epoch, which works only from a finished run.
4. **Batches are never shuffled in supervised training.** Consecutive records come from the same game. This affects the result, not only the speed. It was left alone because it changes every supervised run.
5. **There is no record limit.** The planned tests with 256 and 10,000 records need a setting or prepared files. The runner also cannot validate on its own training records, as an overfitting test would.
6. **The pilot's generation seed is public in Git.** See below.

## Priority 2

7. **There is no symbolic baseline** for training views. The uniform baseline ignores requests, so beating it is a low bar.
8. **The model does not see all the evidence it is given.** The encoder drops the cards of `initial_hand`, and the assignments of `own_declaration` and `declaration_result`. Changing this changes the model input.
9. **Nothing evaluates on the test split.** `load_supervised_jsonl(path, "test")` loads it, but there is no command for a final measurement.
10. **With `allowOverwrite` off, a rerun fails only after training,** when it saves `supervised.pt`.
11. **Imitation validates once, after the last epoch,** so it has no validation curve or early stopping.

## Priority 3

12. Checkpoints made from a view directory have no dataset checksum. The run metadata does have a fingerprint.
13. The uniform baseline is recomputed after every epoch although it cannot change.
14. `wallClockSeconds`, `maxUpdates` and `memoryLimitMb` have no effect on supervised training.
15. `iter_training_views` finds duplicate decisions within a block but not across blocks.
16. `ruff check` already failed in `validate_views.py`, `agent.py` and `rollouts.py`. CI does not run it.
17. W&B sweeps, alerts and a weights-only artifact export are not implemented.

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

Imitation ignoring the stored split; the baseline counting the player's own seat; its calibration error; the constant constraint violation rate; supervised training continuing after a nonfinite loss. The same work fixed problems that were not listed before: the auxiliary ownership loss failed on every rollout, records without unknown cards could stop a run, imitation checked for overlap only after training, and live game IDs contained the deal seed.
