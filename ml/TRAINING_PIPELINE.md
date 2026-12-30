# Production training settings

Long supervised and imitation runs can turn on the settings in the `production` object of a training config. They extend the streaming loader and trainers described in [README.md](README.md). Every setting is off or neutral by default. The `configs/training/kaggle_*.json` files turn them on.

On the command line, change one setting with `--set production.KEY=VALUE`.

## Settings

| Setting                                         | Default    | Meaning                                                              |
| ----------------------------------------------- | ---------- | -------------------------------------------------------------------- |
| `validationCacheDir`                            | null       | Folder that keeps the result of validating a dataset                 |
| `subsetMode`                                    | `random`   | `random` samples records; `games` takes whole games                  |
| `precision`                                     | `fp32`     | `fp32`, `fp16`, `bf16` or `auto`                                     |
| `gradientAccumulation`                          | 1          | Batches per optimizer update                                         |
| `maxBatchEvents`                                | null       | Limit on records times tokens in one forward pass                    |
| `lengthBucketing`                               | false      | Group the records of one update by history length                    |
| `lrSchedule`, `warmupSteps`, `minLrRatio`       | `constant` | `constant`, `cosine` or `linear`                                     |
| `maxOptimizerSteps`                             | null       | Stop at this global step                                             |
| `timeBudgetSeconds`, `stopMarginSeconds`        | null, 0    | Stop this long before the budget ends                                |
| `checkpointEverySeconds`                        | null       | Save when this much time has passed since the last save              |
| `recoveryCheckpoints`                           | 0          | Number of earlier checkpoints kept in `recovery/`                    |
| `emergencyCheckpoint`                           | false      | Save when interrupted between updates. MAPPO and self-play always do |
| `remoteBackupBackend`, `remoteBackupTarget`     | `none`     | `none`, `filesystem` or `kaggle`, and where backups go               |
| `remoteBackupEverySeconds`                      | 3600       | Shortest time between backups                                        |
| `validateImitation`                             | false      | Validate imitation during training and keep the best actor           |
| `validationEveryEpochs`, `validationEverySteps` | 1, null    | Validation cadence                                                   |
| `validationBatchSize`                           | null       | Batch size for validation                                            |
| `selectionMetric`                               | `nll`      | Imitation selection by `nll` or `accuracy`                           |
| `earlyStoppingMinDelta`                         | 0          | Smallest improvement that counts                                     |
| `detailedMetrics`                               | false      | Log padding, history length, progress and checkpoint age             |

The top-level `memoryLimitMb` also stops supervised and imitation training when the process tree uses more memory. It needs `psutil`.

## Validation reuse

```bash
python -m literature_ai.data.validation_cache <bundle> --cache-dir <folder> --workers 8
```

[`validation_cache.py`](literature_ai/data/validation_cache.py) stores the index that `ViewIndex` builds. Without `--cache-dir`, the command uses `LITERATURE_VALIDATION_CACHE` or the user's cache folder. The cache is never written inside the dataset. A stored index is reused only when all of these match:

- the SHA-256 of the actual bytes of every manifest, provenance file and shard
- the dataset and training-view schema versions
- the eligibility contract and approved imitation policies
- the split version
- the source of `literature_ai/data` and `literature_ai/contracts` and the installed generator hash

A damaged cache file causes a new validation. A changed dataset is validated again and refused if it is invalid.

## Updates

One optimizer update covers `batchSize x gradientAccumulation` records. With `lengthBucketing` these records are sorted by history length, and with `maxBatchEvents` a pass is cut short when `records x (longest history + 55)` would exceed the limit. Histories are never shortened, and a single record longer than the limit forms a pass of its own.

Accumulated losses are weighted by the number of scored cards or actions. `global_step` counts updates. An fp16 update skipped by the gradient scaler still advances it and is counted in `train/skipped_updates`.

`auto` chooses bf16 when the GPU supports it natively, otherwise fp16, and fp32 on CPU. Losses are computed in fp32. Imitation scores all demonstrations of a batch in one pass.

The learning-rate schedule keeps the length it was planned for when a run is resumed.

## Stopping

The run status is `finished`, `step_budget`, `time_budget` or `memory_budget`. A budget stops the run between updates and saves `<stage>-latest.pt` at that point. A nonfinite loss or gradient stops training and keeps the last checkpoint. With fp16, a nonfinite gradient skips the update and lowers the scale.

## Checkpoints and resume

`<stage>-latest.pt` and `<stage>.pt` keep their usual meaning. With `validateImitation`, `imitation.pt` holds the best actor and also the latest weights, so it can be resumed.

`recoveryCheckpoints` copies each verified save to `recovery/<stage>-<step>.pt`. Resume from a folder with:

```bash
python -m literature_ai.training.runner --stage supervised --resume <checkpoint-folder> \
  --set datasetPath=<new-path> --set checkpointDir=<folder> --set logDir=<folder>
```

This picks the newest checkpoint that loads and holds finite weights. If the validation path was the same as the training path, moving the training path moves both.

Budgets, checkpoint timing, backup settings, precision and the cache folder may change on resume. Settings that define an update or model selection must stay the same.

### Reinforcement learning

A checkpoint always lies between two updates. It holds the weights, both optimizers, the random generators, the opponent pool, the curriculum and the progress, so a resumed run ends with exactly the weights of a run that was never stopped. A game in progress is never saved: a resumed run plays it again from the start.

- **Interrupts:** Ctrl+C or a termination signal lets the running update finish, saves `mappo-latest.pt` or `self_play-latest.pt`, and stops. A second one stops at once and saves nothing, so the last saved update counts.
- **Time limits:** a game that is cut off by `wallClockSeconds` or `timeBudgetSeconds` is dropped, not trained on. The run ends with status `time_budget`, or `game_budget` when `maxGames` is used up.
- **Budgets:** a stopped run continues to its original `maxUpdates`. Resuming a finished run, or setting another `maxUpdates`, adds that many updates.
- **Fixed settings:** a resume refuses other values for the PPO, reward, difficulty and game length settings.
- **Not supported:** learning rate schedules, warmup, mixed precision and gradient accumulation. A configuration that asks for them is refused.

#### Seeds and evaluation baselines

Since 2026-12-30, MAPPO, self-play and evaluation games take their deals, thinking times and seat order from the dataset generator's code. Before that, the bridge used its own shuffle, which was biased, and its clock moved only when a stage expired.

- **A seed now plays another game.** The same seed still gives the same game every time, also in a new engine process. It does not give the game that it gave before the change, and seed 0 is no longer the same as seed 1.
- **Old results cannot be compared.** Win rates and other results from games played before the change need a new baseline: evaluate the reference policies again with the current code, and compare new policies only with that.
- **Old MAPPO and self-play checkpoints** still load, but a resumed run continues with the new games. Start such runs again. Ownership and imitation checkpoints are not affected, because those stages do not use the bridge.
- **One difference from the dataset remains.** The generator lets a seat run past its deadline on purpose about 1% of the time. In the bridge, a seat that can act always acts in time.

The rules and rewards did not change.

MAPPO saves `mappo-<update>.pt` every `checkpointFrequency` updates or `checkpointEverySeconds`, and prunes only those files. Self-play saves `self_play-latest.pt` every `checkpointEverySteps` updates or `checkpointEverySeconds`. Policy snapshots (`*.snapshot.pt`) cannot resume training, and a moved self-play checkpoint finds its snapshots beside it.

## Backups

Backups are off by default. `filesystem` writes to a folder and `kaggle` adds versions to an existing private dataset named `owner/dataset`. Each backup is a bundle with a `bundle.json` listing SHA-256 values. Bundles are published in the background and never replace earlier versions. A failed backup is retried and reported without stopping training.

```bash
python -m literature_ai.training.persistence discover <folder>
python -m literature_ai.training.persistence verify <bundle>
python -m literature_ai.training.persistence restore <bundle> <folder>
python -m literature_ai.training.persistence pack <bundle> <latest.pt> [more.pt ...]
```

## Held-out evaluation

```bash
python -m literature_ai.training.heldout --checkpoint supervised.pt --dataset <bundle> \
  --output report.json --split test --confirm-final-test
```

The test split requires `--confirm-final-test`. Evaluation refuses games that trained or selected the checkpoint and checks that no parameter changed.
