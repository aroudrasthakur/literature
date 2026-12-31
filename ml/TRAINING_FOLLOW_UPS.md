# Training follow-ups

Open issues, updated on 2026-12-30 after the MAPPO work on `perf/mappo-parallel`. Priority 1 items block full-pilot or production training.

## Priority 1

1. **The pilot views must be exported again.** The loader now recomputes the eligibility flags and refuses exports made before generator `0.6.0`. Use commit `86f32ce` and the steps in [DATA_GENERATOR.md](../docs/DATA_GENERATOR.md#export-the-pilot-again), because later commits refuse the pilot's generator version. No game is regenerated. [readiness.md](../benchmark/phase-6/final-cleanup/readiness.md) expects 91,660 imitation records instead of 96,344.
2. **The pilot's generation seed is public in Git.** See below.

## Priority 2

3. **There is no symbolic baseline** for training views. The uniform baseline ignores requests, so beating it is a low bar.
4. **The model does not see all the evidence it is given.** The encoder drops the cards of `initial_hand`, and the assignments of `own_declaration` and `declaration_result`. Changing this changes the model input.
5. **The production settings have only been tested on CPU.** Mixed precision, the Kaggle notebook and Kaggle backups still need a GPU run. Start with the pilot in [KAGGLE.md](KAGGLE.md).
6. **Imitation validation during training is opt-in.** Set `production.validateImitation` for a validation curve and early stopping.
7. **Checkpoints store game IDs in plain text.** Keep checkpoint backups private.
8. **Offline value labels are unused.** The critic needs full hands, which training views do not contain.
9. **Approved imitation policies are listed twice.** Python holds fixed policy IDs that include a settings hash. After a change to a heuristic's settings, update `APPROVED_IMITATION_POLICIES` and `contracts/imitation-eligibility.json`, or its records are refused.

### Before a real MAPPO run

[KAGGLE_MAPPO.md](KAGGLE_MAPPO.md) has the steps. Not verified yet:

- **The real imitation checkpoint.** MAPPO was started only from an imitation checkpoint made by a test, with random weights. Run `checkpoint_check` on the real one first.
- **Kaggle.** Neither the speed, the best number of environments, stopping and resuming, nor the backups were tried there. The measurements are from one laptop with Windows.
- **Learning.** The tests show that updates are calculated correctly, not that a policy gets stronger. The longest run here had eight updates.
- **Termination signals.** The tests raise the interrupt inside the process. A real stop by Kaggle was not tried.

Open:

- **The critic starts untrained.** Imitation does not train it, so the first updates move a trained actor with poor advantages. The low actor learning rate limits the damage. Training only the critic for the first updates would avoid it, but no setting for that exists.
- **No early stop on KL.** An update always runs all its epochs. Watch `mappo/approx_kl`.
- **Growing games.** Games got longer in every test run. If `mappo/truncation_rate` rises above a few percent in the pilot, raise the limits before the long run.
- **Low ratings.** Heuristics that forget a lot can play without end, so games at low ratings are often truncated. See [game length](TRAINING_PIPELINE.md#game-length-and-truncation).
- **Python limits the speed.** Reading and encoding each decision costs more than the engine or the GPU. See the [measurements](../benchmark/mappo-parallel/README.md). Encoding in the engine processes, or sending only new events, would be the next step.
- **What the critic sees.** It is not told whose turn it is outside the acting seat, the time left or the set being declared. Adding this changes the critic's shape and its checkpoints.
- **A Rust engine** is still not worthwhile, for the same reason.
- **Auxiliary ownership loss:** it still runs one record at a time and keeps raw observations in memory. With a frozen encoder it changes nothing, so leave `auxBeliefCoef` at 0 there.

## Priority 3

10. `wallClockSeconds` and `maxUpdates` have no effect on supervised training. Use `production.timeBudgetSeconds` and `production.maxOptimizerSteps`.
11. CI does not run `ruff`. On `main` at `4a35e1b` it reports two long lines in `persistence.py` and `supervised.py` and one import order in `test_ownership_projection.py`.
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

## Fixed on 2026-12-30

- **Games:** endgame votes that never ended; a crash when a declarer's teammates hold no cards; a crash after every finished game; rewards shifted by one step for each expired stage; a biased shuffle; a clock that stood still; difficulty ratings that did not reach the memory; seed 0 playing the same game as seed 1.
- **MAPPO:** CUDA runs failing at the first decision; the same minibatch order in every update; the encoder's learning rate being ignored in joint fine-tuning, which also trained on outdated ownership.
- **Recovery:** interrupts saving half an update; resumed runs repeating their whole budget; settings not compared on resume; a resumed opponent pool losing its size and snapshot settings; ignored settings accepted silently.
- **Training scale:** one game for each update; game limits that cut every game before anyone won; a critic that could learn only the raw size of the rewards.
- **Evaluation:** wrong declarations counted as correct, and the last one of a game missed; repeated requests counted once; both teams mixed in one figure; memory sizes always 0; no heuristic opponents; games cut after 12 to 24 transitions.
- **Engine processes:** no time limit for an answer; Ctrl+C stopping the engine while the last update still needed it.
- **CUDA resume:** the encoder was frozen only in the first update, so the first games after a resume were rounded differently.
- **Speed:** [benchmark/mappo-training](../benchmark/mappo-training/README.md) has the measurements.

## Fixed on 2026-12-28

- **Dataset commands:** a refused `corpus-merge` deleting the manifest of its output folder; merge and export clearing `<output>.tmp` or a filled output folder without checking for a dataset; a failed resume deleting the manifest and damaged blocks too early; older corpora crashing the export; merges that Python could not read; damaged files raising raw decompression or text errors.
- **Training:** imitation ignoring the stored split; the baseline counting the player's own seat, and its calibration error; the constant constraint violation rate; supervised training continuing after a nonfinite loss; the auxiliary ownership loss failing on every rollout; records without unknown cards stopping a run; imitation checking for overlap only after training; live game IDs containing the deal seed.
- **Data intake, on `main`:** duplicates across blocks; games and deal groups that cross splits in nested datasets; stale eligibility flags; the remaining `ruff` errors.
- **After the merge:** W&B gave different multi-block datasets the same fingerprint, because their top manifest holds no checksums; a record that is not natural play was refused when it was validated a second time.
- **Training speed and memory:** the ownership loss is computed for a whole batch at once; records are streamed instead of held in memory, and read faster; supervised batches are shuffled; training and validation have record limits; supervised and imitation training save after every epoch and resume exactly; existing results stop a run before it starts; checkpoints store the fingerprints of their data. [README.md](README.md#speed-and-memory) has the measurements.
