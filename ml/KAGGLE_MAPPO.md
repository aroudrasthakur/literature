# MAPPO on Kaggle

This guide starts MAPPO from a finished imitation checkpoint on a Kaggle GPU. Follow the steps in order: each one can stop the next.

**Still pending validation:**

- **The real imitation checkpoint.** Only checkpoints made for tests, with random weights, were loaded so far. Step 4 checks the real one.
- **Performance on Kaggle.** All speeds were measured on one laptop. Step 7 measures them on Kaggle.
- **Recovery from a remote backup.** It was never tried against the real Kaggle service. Step 11 checks it.
- **Learning.** No run has shown yet that MAPPO makes the policy stronger. Steps 5 and 12 measure it.

Use a new notebook session. Nothing here touches a session in which imitation training is still running.

The commands are for one Bash session. In a notebook, put them in `%%bash` cells and repeat the block of variables from step 2 at the top of each cell.

## 1. Check out the code

```bash
git clone --branch main https://github.com/aroudrasthakur/literature.git /kaggle/working/literature
cd /kaggle/working/literature
git rev-parse HEAD
```

Write the commit down, and check out the same one when you resume in another session.

## 2. Install the dependencies

MAPPO plays its games in the TypeScript engine, which needs Node 24. Keep Kaggle's GPU build of PyTorch, and do not run `uv sync`.

```bash
cd /kaggle/working
NODE=node-v24.11.1-linux-x64
curl -fsSLO "https://nodejs.org/dist/v24.11.1/$NODE.tar.xz"
curl -fsSL https://nodejs.org/dist/v24.11.1/SHASUMS256.txt | grep "$NODE.tar.xz" | sha256sum -c -
tar -xJf "$NODE.tar.xz"
export PATH="/kaggle/working/$NODE/bin:$PATH"
cd /kaggle/working/literature
npm ci --no-audit --no-fund
cd ml
python -c "import torch; print(f'torch=={torch.__version__}')" > /kaggle/working/torch-constraint.txt
pip install -q -c /kaggle/working/torch-constraint.txt \
  "numpy>=2.1.0" "pettingzoo>=1.24.0" "gymnasium>=1.0.0" "psutil>=6.0.0" "nvidia-ml-py>=12.535.0"
python -m literature_ai.training.kaggle_env check
node --experimental-strip-types --test bridge/scripted.test.ts
```

Repeat this in every later cell:

```bash
set -euo pipefail
export PATH=/kaggle/working/node-v24.11.1-linux-x64/bin:$PATH
export PYTHONPATH=/kaggle/working/literature/ml
cd /kaggle/working/literature/ml
RUNS=/kaggle/working/runs
```

## 3. Restore the imitation checkpoint

Attach the output of the imitation run as a private input. If it is a bundle, which has a `bundle.json`, restore it. This checks every SHA-256:

```bash
python -m literature_ai.training.persistence discover /kaggle/input
python -m literature_ai.training.persistence restore <bundle-folder> $RUNS/imitation
```

If it is a plain file, copy it:

```bash
mkdir -p $RUNS/imitation
cp "$(find /kaggle/input -name imitation.pt -print -quit)" $RUNS/imitation/imitation.pt
```

Use `imitation.pt`, which holds the selected actor, and not `imitation-latest.pt`.

## 4. Check that MAPPO can use it

```bash
python -m literature_ai.training.checkpoint_check --device cuda \
  --checkpoint $RUNS/imitation/imitation.pt --output $RUNS/checkpoint-check.json
```

It lists missing, unexpected, misshapen and nonfinite weights, loads the file as the trainer does, plays two complete games and makes one update in a temporary folder. It fails if `problems` is not empty. Continue only if:

- `problems` and `warnings` are both empty,
- `update.completedGames` is 2.

`criticIsUntrained` should be `true`, because imitation does not train the critic. It is `false` without harm if the ownership and imitation runs had different seeds. Otherwise find out where the critic came from.

## 5. Measure the imitation policy

```bash
OPPONENTS="random-legal heuristic-balanced heuristic-bold heuristic-cautious"
python -m literature_ai.training.evaluation_runner --profile standard --device cuda \
  --checkpoint $RUNS/imitation/imitation.pt --output $RUNS/evaluation/imitation --opponents $OPPONENTS
python -m literature_ai.training.evaluation_runner --profile standard \
  --reference heuristic-balanced --output $RUNS/evaluation/balanced --opponents $OPPONENTS
```

Each opponent gets 200 games on 100 deals. The results are in `summary.json` and in one folder for each opponent. This is the baseline that MAPPO has to beat, so keep it.

## 6. Smoke tests on the GPU

One game at a time, then eight at a time, with three updates each:

```bash
python -m literature_ai.training.runner --stage mappo --config configs/training/kaggle_mappo_smoke_single.json
python -m literature_ai.training.runner --stage mappo --config configs/training/kaggle_mappo_smoke_parallel.json
```

Both must print `"updates": 3` without an error.

## 7. Measure the environment counts

```bash
nproc
for WORKERS in 1 2 3; do
  python -m literature_ai.training.parallel_benchmark --device cuda --batch-size 512 \
    --games 32 --environments 1 8 16 32 --workers $WORKERS --output $RUNS/benchmark/workers-$WORKERS.json
done
```

Every count plays the same 32 games, so the results can be compared.

## 8. Choose the configuration

`decisions_per_second` includes the PPO update. Take the smallest `parallelEnvironments` within 5% of the fastest, and the smallest `bridgeWorkers` for it. Check `usage.peak_vram_mb` and `usage.process_ram_mb_peak` against the machine. Then use the values in the next steps:

```bash
ENVIRONMENTS=32
WORKERS=2
SPEED="--set parallelEnvironments=$ENVIRONMENTS --set bridgeWorkers=$WORKERS"
```

Add these lines to the block of variables in every later cell. The two settings change the speed and not what is learned. `gamesPerUpdate` and `batchSize` do change learning, so keep them unless the memory is too small. `gamesPerUpdate` must be at least `parallelEnvironments`.

## 9. Pilot of 45 minutes

```bash
python -m literature_ai.training.runner --stage mappo \
  --config configs/training/kaggle_mappo_pilot.json $SPEED
```

It stops by itself after `production.timeBudgetSeconds` with the status `time_budget`. To back up during the pilot, create an empty private Kaggle dataset for MAPPO alone, add `KAGGLE_API_TOKEN` as a secret, load it with `load_secrets` as in [KAGGLE.md](KAGGLE.md#8-save-checkpoints), and add:

```bash
  --set production.remoteBackupBackend=kaggle \
  --set production.remoteBackupTarget=OWNER/literature-mappo-checkpoints
```

Look at the last lines of the log:

```bash
tail -n 3 $RUNS/mappo-pilot/logs/*/metrics.jsonl
```

Do not go on to a long run if `mappo/truncation_rate` is above 0.05, `mappo/illegal_actions` is not 0, `mappo/approx_kl` stays above 0.03, or `mappo/explained_variance` does not rise.

## 10. Interrupt and resume

```bash
python -m literature_ai.training.runner --stage mappo --config configs/training/kaggle_mappo_pilot.json $SPEED \
  --set checkpointDir=$RUNS/mappo-interrupt --set logDir=$RUNS/mappo-interrupt/logs \
  --set production.timeBudgetSeconds=900 &
TRAINING=$!
sleep 300
kill -TERM $TRAINING
wait $TRAINING || true
ls -l $RUNS/mappo-interrupt
python -m literature_ai.training.runner --stage mappo --resume $RUNS/mappo-interrupt --device cuda \
  --set production.timeBudgetSeconds=300
```

The first run finishes its update, writes `mappo-latest.pt` and stops. The second continues from there. `--stage mappo` with a folder picks the newest sound checkpoint. In another session, attach or download the bundle first, restore it as in step 3 into `$RUNS/mappo-pilot`, and resume that folder with `--set checkpointDir=... --set logDir=...`.

## 11. Check the remote backup

A backup counts only after it was downloaded again and its SHA-256 values matched. Check it from outside as well:

```bash
grep -h remote_backup $RUNS/mappo-pilot/logs/*/metrics.jsonl | tail -n 1
kaggle datasets download OWNER/literature-mappo-checkpoints -p /kaggle/working/backup-check --unzip
python -m literature_ai.training.persistence discover /kaggle/working/backup-check
python -m literature_ai.training.persistence verify /kaggle/working/backup-check
```

`checkpoints/remote_backup_step` must be the last saved update, and `checkpoints/remote_backup_failures` 0. If the download of the whole dataset answers 404, download `bundle.json` and each file in it with `-f`.

## 12. Evaluate the MAPPO policy

The same deals as in step 5, and the imitation policy as an opponent:

```bash
python -m literature_ai.training.evaluation_runner --profile standard --device cuda \
  --checkpoint $RUNS/mappo-pilot/mappo.pt --output $RUNS/evaluation/mappo-pilot \
  --opponents random-legal heuristic-balanced heuristic-bold heuristic-cautious $RUNS/imitation/imitation.pt
```

Compare `win_rate_by_deal` and `set_difference_by_deal` with step 5. With 100 deals the interval is wide, so use `--profile extended` before you call a small difference an improvement.

## Production run

Only after all steps above passed:

```bash
python -m literature_ai.training.runner --stage mappo --config configs/training/kaggle_mappo.json $SPEED \
  --set production.timeBudgetSeconds=36000 --set production.stopMarginSeconds=600 \
  --set production.remoteBackupBackend=kaggle \
  --set production.remoteBackupTarget=OWNER/literature-mappo-checkpoints
```

Set the budget below the time that is left in the session.

## Why these settings

They are careful starting values, not tuned ones. No long MAPPO run has been made.

| Setting                               | Value                             | Reason                                                                                                                                                             |
| ------------------------------------- | --------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `gamesPerUpdate`                      | 32                                | About 7,000 to 13,000 decisions for each update. One game says little about winning, because it has only one winner                                                |
| `parallelEnvironments`                | 32                                | All games of an update together. For 32 games, 32 were the fastest on the test laptop, 5% ahead of 16. Kaggle may differ, so measure in step 7                     |
| `bridgeWorkers`                       | 2                                 | 7% to 14% faster than one on the laptop. Four added only another 3%                                                                                                |
| `maxTransitionsPerGame`               | 2000                              | Complete games: the longest in training so far took 662, and lengths grew during training. See [the measurements](TRAINING_PIPELINE.md#game-length-and-truncation) |
| `batchSize`, `ppoEpochs`              | 512, 4                            | About 60 to 100 optimizer steps for each update. More would move the policy too far from the one that played                                                       |
| `actorLearningRate`                   | 0.0001                            | A third of the imitation rate, so that noisy early updates do not destroy what imitation learned                                                                   |
| `criticLearningRate`                  | 0.001                             | The critic starts from random weights and has to catch up                                                                                                          |
| `freezeBeliefEncoder`                 | true                              | Keeps the ownership model as trained, and lets each update reuse its outputs                                                                                       |
| `ppoClip`, `gradClip`                 | 0.2, 0.5                          | Usual PPO values, unchanged from the earlier configurations                                                                                                        |
| `entropyCoef`                         | 0.01                              | Unchanged. Lower it if `mappo/entropy` rises above the level after imitation                                                                                       |
| `gamma`, `gaeLambda`                  | 0.99, 0.95                        | Unchanged. They count engine transitions, so a win 100 transitions ahead still counts for 37%                                                                      |
| Advantages                            | normalized over the update        | All games together, as PPO usually does. This is not configurable                                                                                                  |
| `valueNormalization`, `valueScale`    | `fixed`, 100                      | The critic learned much faster in short test runs. See the [measurements](../benchmark/mappo-parallel/README.md#value-normalization)                               |
| Opponents                             | the current policy                | MAPPO always plays against itself. Mixed opponents belong to the later `self_play` stage                                                                           |
| `difficulty`                          | 100                               | Full memory. Low ratings give very long games                                                                                                                      |
| Evaluation                            | separate command                  | Training does not evaluate. Evaluate the numbered checkpoints that you want to compare                                                                             |
| `checkpointFrequency`                 | 10 in the pilot, 50 in production | Numbered files for comparison, of about 4 MB each                                                                                                                  |
| `production.checkpointEverySeconds`   | 300 and 600                       | The most work that a killed session loses, apart from the current update                                                                                           |
| `production.remoteBackupEverySeconds` | 1200                              | Each backup uploads and downloads a new dataset version                                                                                                            |
| `production.timeBudgetSeconds`        | 2700 and 36000                    | 45 minutes, and 10 hours. The margin leaves time for the last save and backup                                                                                      |

An interruption loses at most the games of the current update. The whole update is played again with the same seeds.
