# Training on Kaggle

This guide runs supervised ownership training and imitation training in a Kaggle notebook. [notebooks/kaggle_training.ipynb](notebooks/kaggle_training.ipynb) contains the same steps as cells. Nothing here has been run on Kaggle yet, so start with the pilot.

Kaggle's hardware, Python version, CUDA version and session limit change over time. The setup inspects the runtime it gets.

## Configurations

| File                                      | Purpose                                                  |
| ----------------------------------------- | -------------------------------------------------------- |
| `configs/training/kaggle_pilot.json`      | 10,000 training and 2,000 validation records, two epochs |
| `configs/training/kaggle_pilot_100k.json` | 100,000 records. Run only with the owner's approval      |
| `configs/training/kaggle_supervised.json` | Full ownership pretraining                               |
| `configs/training/kaggle_imitation.json`  | Imitation from the best ownership checkpoint             |

All four use `device: cuda`, `production.precision: auto`, an effective batch of 64 records and `/kaggle/working` for output. Remote backup is off until you enable it. The settings are explained in [TRAINING_PIPELINE.md](TRAINING_PIPELINE.md).

## 1. Start a notebook

Create a private Kaggle notebook and import `ml/notebooks/kaggle_training.ipynb`, or run the commands below. The commands are written for one Bash session; in a notebook, put each block in a `%%bash` cell and repeat the `cd` and variable assignments. In the notebook settings, choose a GPU accelerator and turn on Internet access.

## 2. Install dependencies

Pin the exact commit. Keep Kaggle's GPU build of PyTorch. Do not run `uv sync` or `uv run`, because `pyproject.toml` pins the CPU build.

```bash
git clone https://github.com/aroudrasthakur/literature.git /kaggle/working/literature
cd /kaggle/working/literature
git checkout <full-commit-sha>
cd ml
python -c "import torch; print(f'torch=={torch.__version__}')" > /kaggle/working/torch-constraint.txt
pip install -q -c /kaggle/working/torch-constraint.txt \
  "numpy>=2.1.0" "pettingzoo>=1.24.0" "gymnasium>=1.0.0" "psutil>=6.0.0" "nvidia-ml-py>=12.535.0"
export PYTHONPATH=/kaggle/working/literature/ml
```

The project needs Python 3.12 or later and PyTorch 2.5 or later. Clone the whole repository: dataset validation reads `packages/simulator/src/version.ts` to recognise the installed generator.

## 3. Set up W&B

W&B is optional. Add a Kaggle secret named `WANDB_API_KEY` under Add-ons, Secrets, and attach it to the notebook. Then, in a Python cell:

```python
from literature_ai.training.kaggle_env import load_secrets

print(load_secrets(["WANDB_API_KEY"]))  # prints only whether each secret was found
```

```bash
pip install -q -c /kaggle/working/torch-constraint.txt "wandb>=0.19.0"
```

Pass `--wandb online` to the runner. Without a key, leave `--wandb disabled` and use the local logs.

## 4. Attach the private dataset

Upload the contents of the `merged-views` bundle as a private Kaggle dataset, keeping `manifest.json`, `restricted-provenance.json` and the `source-*` folders. Attach it to the notebook. Kaggle mounts inputs read-only under `/kaggle/input`, and the loader only reads from there.

```bash
DATASET=$(python -m literature_ai.training.kaggle_env find-dataset)
echo "$DATASET"
```

If more than one bundle is attached, set `DATASET` to the folder that holds the top `manifest.json`.

## 5. Validate the environment and the dataset

```bash
python -m literature_ai.training.kaggle_env check --commit <full-commit-sha>
python -m literature_ai.data.validation_cache "$DATASET" \
  --cache-dir /kaggle/working/literature-cache --workers "$(nproc)"
```

`check` prints the Python and PyTorch versions, the GPU name, its memory and the precision that `auto` will choose. It exits with an error if something is missing.

The first validation pass reads every record. Later runs in the same session reuse the index after hashing the dataset files again. A new session validates again unless you carry over the cache folder, which is reused only when every file's bytes and the validator code match.

## 6. Run the GPU pilot

```bash
python -m literature_ai.training.runner --stage supervised \
  --config configs/training/kaggle_pilot.json \
  --set "datasetPath=$DATASET" \
  --set production.validationCacheDir=/kaggle/working/literature-cache --wandb disabled
```

Check that the output has no `status` field, and look at the metrics under `/kaggle/working/runs/pilot/logs`. Compare settings with `--set dataWorkers=...` and `--set batchSize=...` before a long run. Resume requires the same batch settings, so choose them before starting. The worker count may change later.

## 7. Start ownership pretraining

Set the time budget below the remaining session time shown by Kaggle.

```bash
python -m literature_ai.training.runner --stage supervised \
  --config configs/training/kaggle_supervised.json \
  --set "datasetPath=$DATASET" \
  --set production.validationCacheDir=/kaggle/working/literature-cache \
  --set production.timeBudgetSeconds=36000 --set production.stopMarginSeconds=600
```

When the budget runs out, training stops after an optimizer update, saves `supervised-latest.pt` and reports `time_budget`.

## 8. Save checkpoints

`supervised-latest.pt` is written to `/kaggle/working/runs/supervised` every 500 updates or 300 seconds and after each epoch. The last three saves are also kept in `recovery/`. The best validation model is `supervised.pt`.

Files in `/kaggle/working` disappear when an interactive session ends unless you save them. Pack a bundle:

```bash
RUN=/kaggle/working/runs/supervised
python -m literature_ai.training.persistence pack /kaggle/working/supervised-bundle \
  "$RUN/supervised-latest.pt" "$RUN/supervised.pt"
```

Then download the bundle or save it as a private Kaggle dataset from the notebook output.

To back up automatically during training, create an empty private Kaggle dataset, add `KAGGLE_API_TOKEN` or `KAGGLE_USERNAME` and `KAGGLE_KEY` as secrets, load them with `load_secrets`, install the `kaggle` CLI, and add:

```bash
--set production.remoteBackupBackend=kaggle \
--set production.remoteBackupTarget=OWNER/literature-checkpoints
```

Each backup adds a new dataset version and downloads it again to verify the SHA-256 values. Backups run in the background. A failure is retried a bounded number of times and reported in the logs. This path has not been tested against the real Kaggle service.

If a session is killed abruptly, progress since the last completed backup is lost.

## 9. Resume in a new session

Attach the checkpoint bundle as a private input, repeat steps 2 to 5 with the same commit, and run:

```bash
python -m literature_ai.training.persistence discover /kaggle/input
RUN=/kaggle/working/runs/supervised
CKPT=$(python -m literature_ai.training.persistence restore <bundle-folder> "$RUN")
python -m literature_ai.training.runner --resume "$CKPT" \
  --set "datasetPath=$DATASET" --set "checkpointDir=$RUN" --set "logDir=$RUN/logs" \
  --set production.validationCacheDir=/kaggle/working/literature-cache \
  --device cuda --set production.timeBudgetSeconds=36000
```

`restore` checks every SHA-256 before copying. Resume refuses a different dataset or changed training settings.

## 10. Start imitation from the best ownership checkpoint

```bash
python -m literature_ai.training.runner --stage imitation \
  --config configs/training/kaggle_imitation.json \
  --set "demonstrationPath=$DATASET" --set "validationDemonstrationPath=$DATASET" \
  --set production.validationCacheDir=/kaggle/working/literature-cache \
  --set initCheckpoint=/kaggle/working/runs/supervised/supervised.pt
```

This starts a new stage with fresh optimizer state. `--resume` is only for continuing the same stage.

## 11. Run the final evaluation

Do this once, after model selection is finished:

```bash
python -m literature_ai.training.heldout \
  --checkpoint /kaggle/working/runs/supervised/supervised.pt \
  --dataset "$DATASET" --output /kaggle/working/final-test.json \
  --device cuda --workers 2 --validation-cache-dir /kaggle/working/literature-cache \
  --confirm-final-test
```

## MAPPO and self-play

The reinforcement learning stages start the TypeScript engine bridge, so they also need Node 24 or later on `PATH`. Install the repository's Node dependencies with `npm ci` from the repository root if the bridge reports missing modules. These stages use `checkpointFrequency` (MAPPO) and `checkpointEverySteps` (self-play) for periodic saves, and both accept `production.checkpointEverySeconds`. They run on CPU and CUDA, but have not been run on Kaggle. See [TRAINING_PIPELINE.md](TRAINING_PIPELINE.md#reinforcement-learning) for stopping and resuming, and the [measurements](../benchmark/mappo-training/README.md) for speed.

`configs/training/mappo.json` and `self_play.json` are small test settings. They stop each game after 32 transitions, while complete games between random players take about 100 to 400, so the reward for winning is never reached. Raise `maxTransitionsPerGame` and `maxDecisions` for real training.
