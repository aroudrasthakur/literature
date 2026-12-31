# Training observability

Every training and evaluation run writes a local log. Weights & Biases (W&B) is optional and off by default. No training command needs an account, a key or a network connection.

## Architecture

| Part                                                          | Role                                                                     |
| ------------------------------------------------------------- | ------------------------------------------------------------------------ |
| [`metrics.py`](literature_ai/training/metrics.py)             | `ExperimentLogger`: one folder per run, JSONL rows, checkpoints, closing |
| [`profiling.py`](literature_ai/training/profiling.py)         | `StepObserver` averages steps and times phases; `SystemMonitor` samples  |
| [`tracking.py`](literature_ai/training/tracking.py)           | `WandbSink`: the only code that talks to W&B                             |
| [`observability.py`](literature_ai/training/observability.py) | Settings, run metadata, and the lists of what may be uploaded            |

The local log is always complete and is written first. A row is on disk as soon as it is logged, so an interrupted run keeps everything up to that point. If W&B fails in any way, it is switched off for that run with a warning and training continues.

### Files

Each run has its own folder. `latest.json` names the newest one.

```text
<logDir>/latest.json
<logDir>/<runId>/config.json      full configuration, including paths and the seed
<logDir>/<runId>/metadata.json    code version, hardware, dataset fingerprint, record counts
<logDir>/<runId>/metrics.jsonl    one row per event
<logDir>/<runId>/summary.json     status: finished, interrupted, failed or a budget stop
<logDir>/<runId>/wandb/           W&B files, in offline or online mode
```

Earlier versions wrote `metrics.jsonl` directly in `logDir`, where runs mixed. Files already there are left alone.

A row has `event`, `global_step`, `epoch`, `wall_clock_seconds`, `timestamp`, `run_id` and `metrics`. The flat fields of older logs, such as `train_loss` and `nll`, are still present on `epoch` and `update` rows. Events are `train`, `epoch`, `validation`, `update`, `evaluation`, `checkpoint`, `backup`, `system` and `resumed`. Numbers that are not finite are stored as `null` and named in `nonfinite`.

`global_step` counts optimizer steps in every stage. All W&B charts use it as the horizontal axis.

## Configuration

Add an optional `observability` block to any file in `configs/training/`:

| Field                | Default           | Meaning                                                                 |
| -------------------- | ----------------- | ----------------------------------------------------------------------- |
| `wandbMode`          | `"disabled"`      | `disabled`, `offline` or `online`                                       |
| `project`            | `"literature-ai"` | W&B project                                                             |
| `entity`             | `null`            | W&B user or team; null uses your default                                |
| `runName`            | `null`            | Display name; null uses the experiment ID and run ID                    |
| `logEverySteps`      | `10`              | Optimizer steps averaged into one `train` row                           |
| `systemEverySeconds` | `15`              | Shortest time between resource samples; `0` turns them off              |
| `resume`             | `"new"`           | `new` starts a run linked to its parent; `continue` extends the old one |
| `initTimeoutSeconds` | `30`              | Longest wait for W&B to start                                           |

`--wandb`, `--run-name` and `--device` override the file. The evaluation runner takes `--wandb`, `--wandb-project`, `--wandb-entity` and `--run-name`.

With `continue`, rows that the old run already logged for the same event, step and epoch are skipped.

## Setup on Windows PowerShell

Keep the environment outside OneDrive, which would otherwise sync several gigabytes. Run everything from the `ml` folder.

### CPU

```powershell
cd ml
$env:UV_PROJECT_ENVIRONMENT = "$env:USERPROFILE\literature-venvs\cpu"
uv sync --extra tracking
$py = "$env:UV_PROJECT_ENVIRONMENT\Scripts\python.exe"
```

### CUDA

The lockfile pins the CPU build of PyTorch, which CI relies on. For a GPU, make a second environment and leave the lockfile alone:

```powershell
cd ml
$venv = "$env:USERPROFILE\literature-venvs\cuda"
uv venv $venv --python 3.12
uv pip install --python "$venv\Scripts\python.exe" "torch>=2.5.0" --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$venv\Scripts\python.exe" --no-sources -e ".[tracking]" pytest
$py = "$venv\Scripts\python.exe"
& $py -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last line must print a version ending in `+cu128` and `True`. An NVIDIA driver is needed, but not the CUDA toolkit. `--no-sources` stops uv from replacing the GPU build with the pinned CPU one. Do not use `uv run` or `uv sync` with this environment, for the same reason.

### Smoke run on synthetic records

```powershell
& $py -m tests.training.observability_helpers runs/observability-smoke/views.jsonl
& $py -m literature_ai.training.runner --stage supervised --config configs/training/observability_smoke.json --wandb offline
```

Add `--device cuda` for the GPU. The records are near copies of each other, so the results say nothing about learning.

### Watch a run live without W&B

```powershell
$logs = "runs\observability-smoke\logs"
$run = (Get-Content "$logs\latest.json" | ConvertFrom-Json).runId
Get-Content "$logs\$run\metrics.jsonl" -Wait -Tail 5
```

## W&B

### Sign in

Copy your key from <https://wandb.ai/authorize>. Either store it once:

```powershell
& $py -m wandb login
```

or set it for one session, without leaving it in the shell history:

```powershell
$secret = Read-Host "W&B API key" -AsSecureString
$env:WANDB_API_KEY = [System.Net.NetworkCredential]::new("", $secret).Password
```

Never put a key in a configuration file. A value that looks like one is rejected.

### Online

```powershell
& $py -m literature_ai.training.runner --stage supervised --config configs/training/observability_smoke.json --wandb online --run-name smoke-online
```

Without a key, the run is recorded offline instead of stopping to ask.

### Offline

Use `--wandb offline`, then upload later:

```powershell
Get-ChildItem "$logs\$run\wandb" -Directory -Filter "offline-run-*" | ForEach-Object { & $py -m wandb sync $_.FullName }
```

### Kaggle

Not tested yet. [KAGGLE.md](KAGGLE.md) has the full workflow. Turn on a GPU and internet access, and add a secret named `WANDB_API_KEY` under Add-ons, Secrets. Clone or attach the repository, then:

```python
import os
from kaggle_secrets import UserSecretsClient
os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")

%cd /kaggle/working/literature/ml
!pip install -q pettingzoo gymnasium "wandb>=0.19.0" psutil nvidia-ml-py
!python -m tests.training.observability_helpers runs/observability-smoke/views.jsonl
!python -m literature_ai.training.runner --stage supervised --config configs/training/observability_smoke.json --device cuda --wandb online
```

This keeps Kaggle's own GPU build of PyTorch. The project needs Python 3.12 or later. If internet access is off, use `--wandb offline` and download the run folder. The reinforcement learning stages also need Node 24.

## What is uploaded

Only names listed in [`observability.py`](literature_ai/training/observability.py) leave the machine. Metrics must be finite numbers. Anything else stays local, and `summary.json` lists the metric names under `not_uploaded`.

- **Uploaded:** listed metrics, hyperparameters, model sizes, Git commit and whether the tree had changes, GPU model, software versions, a SHA-256 fingerprint of the dataset, record and game counts, checkpoint file names, and the project, entity and run names.
- **Never uploaded:** datasets, checkpoints, cards, owners, game or deal IDs, file paths, error messages, environment variables, source code, console output, the host name, or the user name.
- **Training seed:** uploaded for supervised and imitation runs only. In the other stages it also deals the cards, so it would reveal every hidden hand. It is always in the local `config.json`.
- **Generation seeds:** a 256-bit hexadecimal value is refused as an experiment, project, entity or run name, and is never uploaded. The dataset fingerprint is the one exception, because it has the same form.

W&B collects several of these by default, so the settings in `PRIVACY_SETTINGS` turn that off. A W&B version that lacks one of them is refused.

There is no option to upload checkpoints. They hold game IDs, random states and paths. To add one later, export the weights alone.

**Dataset fingerprint.** For a view directory it combines the content checksums of all parts, including those in nested blocks and merged sources. Names, locations and dates do not count, so a copy keeps its fingerprint. If a block is missing there is none. Runs logged before this change used the top manifest only, so their fingerprints cannot be compared with newer ones.

## Metrics

### `train/`, `validation/` and `ownership/`

| Metric                                                         | Definition                                                                                                                    |
| -------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `train/loss`                                                   | Mean batch loss over the steps in the row                                                                                     |
| `train/epoch_loss`                                             | Mean loss over the epoch, weighted by unknown cards (supervised) or by actions (imitation), measured while the weights change |
| `train/effective_batch_size`, `train/skipped_updates`          | With `production.detailedMetrics`: records in one update, and updates skipped by the fp16 scaler                              |
| `train/learning_rate`, `train/grad_norm`                       | The gradient norm is taken before clipping                                                                                    |
| `train/nonfinite_losses`, `train/nonfinite_gradients`          | Steps in the row with an infinite or undefined value; averages leave them out                                                 |
| `validation/loss`                                              | Supervised: mean negative log-likelihood per unknown card. Imitation: per action                                              |
| `validation/best_loss`, `validation/loss_gap`                  | The gap is validation loss minus `train/epoch_loss`                                                                           |
| `validation/early_stopping_stale`, `validation/early_stopped`  | Epochs without improvement, and whether that ended training                                                                   |
| `ownership/nll`                                                | Same value as `validation/loss`                                                                                               |
| `ownership/unknown_accuracy`, `ownership/known_accuracy`       | Share of cards whose most likely owner is right. The loss never trains on known cards                                         |
| `ownership/brier`, `ownership/ece`                             | Multi-class Brier score (0 to 2), and calibration error over ten confidence bins                                              |
| `ownership/constraint_violation_rate`                          | Share of unknown cards whose most likely owner is an ineligible seat                                                          |
| `ownership/ineligible_probability`                             | Mean probability that the model puts on ineligible seats, per unknown card                                                    |
| `ownership/uniform_baseline_*`                                 | The same scores for a guess that gives every eligible owner the same chance                                                   |
| `ownership/by_difficulty/<rating>/*`, `ownership/by_history/*` | Loss, accuracy and records, by memory rating and by number of remembered events                                               |

An unknown card is an unresolved card outside the player's own hand. Only these are scored, except in `known_accuracy`.

**Eligible owners.** For training views these are the seats that can hold the card according to the current table: not the player itself, and not a seat without cards. Past requests are not used, because interpreting them would rebuild the simulator's memory in Python. For version 1 fixtures they are the owners that the stored constraints allow, or the confirmed owner.

**Constraint violations** are measured on the raw prediction, before any constraint masks it. The model is not told which seats are ineligible, so an untrained one violates often. Zero means that it has learned these two rules, not that it uses all the evidence.

**Uniform baseline.** With k eligible owners, its expected accuracy is 1/k, its loss is ln k and its Brier score is 1 - 1/k, averaged over cards. At the start of a game k is 5, so the loss is 1.609.

### `imitation/`

`train_accuracy` and `train_entropy` come from training batches. `action_accuracy`, `policy_entropy` and `by_action/<TYPE>/*` come from the validation file, if one is given. Entropy is in nats. Eligibility counts are in the run configuration. With `production.validateImitation`, validation runs after every epoch and adds `legal_action_compliance` and `by_action/<TYPE>/nll`. Imitation accuracy measures agreement with the demonstrators, not playing strength.

### `data/`

With `production.detailedMetrics`: `records_consumed` and `epoch_completion` in the current epoch, `padding_overhead` (extra token slots relative to the used ones) and `mean_history_length`. Precision mode and effective batch size are in the run metadata.

### `mappo/` and `self_play/`

Each row is one update of `mappo/games` games. Optimizer figures are averages over its minibatches; the flat fields in the local row keep the older meaning, the last minibatch only. Game counts are totals for the run.

- `team_reward_a` and `team_reward_b` are the total reward of one seat on each team, averaged over the games.
- `mean_episode_reward` is the same for the seats that learn. It stays near 0 while the current policy plays both teams, because one side's gain is the other's loss.
- `truncation_rate`, `game_length_mean` and `game_length_max` cover the games of this update. `completed_games` and `truncated_games` are totals.
- `return_mean`, `return_std` and `advantage_std` are in reward units, before the advantages are normalized. `value_center` and `value_spread` are the scale of the critic. `critic_loss` is measured on that scale, so it cannot be compared between values of `valueNormalization`; `explained_variance` can.
- `inference_batch_size` is the average number of decisions scored together. It is far below `environments` when games of very different length end an update.
- `memory_retention` is the share of public events that seats remember when a game ends.
- `self_play/win_rate` counts finished games in which the current policy played for one team only. It is missing until there is one.
- `self_play/opponents_*` counts seats by controller over the run.
- `self_play/policy_version` is the update number.

Joint fine-tuning uses the `mappo/` names. The stage in the run configuration tells them apart.

### `evaluation/`

The measured fields of `evaluation.json`, described in [TRAINING_PIPELINE.md](TRAINING_PIPELINE.md#gameplay-evaluation). Win rate has a Wilson 95% interval. Fields that were not measured are left out.

### `performance/`

`data`, `forward`, `loss`, `backward` and `optimizer` are average seconds per step. On a GPU, forward, backward and optimizer use GPU timestamps, which are read once per row. In imitation, `forward` also covers preparing the records and the loss. Reinforcement learning measures `forward` by CPU clock, and adds `rollout_seconds`, `update_seconds`, `games_per_minute`, and for parallel games the seconds spent waiting for the engine (`bridge_seconds`) and in inference (`inference_seconds`). For supervised training, `loss` is part of the GPU timestamps, and the optimizer step starts after the loss was checked. `data` is the time spent waiting for records and batches. `eta_seconds` covers the remaining training steps, without validation or early stopping.

### `system/`

CPU, RAM and GPU use. Samples are taken when a row is logged, so there are none during a long validation. CPU figures are averages since the last sample. Process CPU can pass 100% with several threads. GPU load and temperature are readings at that moment. Peak memory covers the whole run.

### `checkpoints/`

Size, save time, step, epoch and validation loss. The run summary names the `latest` and `best` files. Supervised and imitation training save after every epoch by default. `production.detailedMetrics` adds `last_step` and `age_seconds`, and remote backups report `remote_backup_*` for availability, failures, age and step.

### Not reported

| Metric                     | Reason                                                                                                   |
| -------------------------- | -------------------------------------------------------------------------------------------------------- |
| Baseline calibration error | It is 0 by definition: confidence and expected accuracy are both 1/k. Kept in the local epoch rows       |
| Imitation legal compliance | Reported only with `production.validateImitation`. The policy scores legal actions, so it should be 100% |
| Imitation loss per epoch   | Reported only with `production.validateImitation`; otherwise validation runs once at the end             |

## Dashboards

W&B groups charts by the part before the slash. For each view below, add line plots with these metrics. The horizontal axis is already `global_step`.

1. **Learning curves:** `train/loss`, `train/epoch_loss` and `validation/loss` in one plot; `validation/loss_gap` in another. A growing gap means overfitting.
2. **Ownership accuracy and calibration:** `ownership/unknown_accuracy` with `ownership/uniform_baseline_accuracy`; `ownership/nll` with `ownership/uniform_baseline_nll`; `ownership/ece`; `ownership/brier`; `ownership/by_history/.*/nll` as a regular expression.
3. **Resources:** `system/gpu_percent`, `system/gpu_peak_allocated_mb`, `system/ram_percent`, `system/gpu_temperature_c`.
4. **Throughput:** `performance/samples_per_second`, and `performance/.*_seconds` stacked.
5. **Reinforcement learning:** `mappo/actor_loss`, `mappo/critic_loss`, `mappo/entropy`, `mappo/approx_kl`, `mappo/clip_fraction`, `mappo/explained_variance`, `mappo/truncation_rate`, `self_play/win_rate`. Training stops by itself on nonfinite numbers, illegal actions and engine failures. Look closer when `approx_kl` stays above about 0.03, `clip_fraction` above 0.3, `explained_variance` stays near 0 after many updates, or `entropy` falls quickly.
6. **Comparison:** group runs by `experimentId`, filter by `stage` and `datasetFingerprint`, and show `validation/best_loss` against `learningRate` or `batchSize`.

## Overhead

Measured on the RTX 3050 Ti laptop with batches of 8 synthetic records and 128 events of history each:

| Device | Step without logging, before the 2026-12-28 speedup | Logging, local only | Logging, W&B offline |
| ------ | --------------------------------------------------: | ------------------: | -------------------: |
| CPU    |                                              180 ms |             0.15 ms |              0.35 ms |
| GPU    |                                              446 ms |             0.73 ms |              0.78 ms |

That was about 0.2% of a step. Steps are now 15 to 30 times faster on the GPU, so the share is larger; it has not been measured again. In whole training loops the difference was smaller than the variation between runs. The first W&B start of a process took 2 to 4 seconds. Online mode has not been measured. To repeat it:

```powershell
& $py -m tests.training.measure_observability --device cpu
```

## Troubleshooting

| Message or symptom                                | What to do                                                              |
| ------------------------------------------------- | ----------------------------------------------------------------------- |
| `W&B is off: ... No module named 'wandb'`         | Install the `tracking` extra as shown above                             |
| `No W&B credentials found`                        | Sign in. The run was recorded offline and can be synced                 |
| `upgrade wandb: this version cannot turn off ...` | Install a newer `wandb`                                                 |
| `W&B logging failed`                              | The local log is complete. `summary.json` has the error                 |
| `cuda was requested but is not available`         | The CPU build of PyTorch is installed. Follow the CUDA steps            |
| No GPU load or temperature                        | Install `nvidia-ml-py`, which is part of the `tracking` extra           |
| `Could not write ... metric rows yet`             | Another program locked the file. The rows are written with the next one |

## Known limitations

- Online mode has been tested against a stand-in only, not the real service. Kaggle and the reinforcement learning stages on a GPU are also untested.
- If the process is killed outright, `summary.json` is missing, and W&B marks the run as crashed. Logged rows remain.
- Supervised training saves checkpoints only at the end, so an interrupted run keeps its metrics but cannot be resumed.

Open work is listed in [TRAINING_FOLLOW_UPS.md](TRAINING_FOLLOW_UPS.md).
