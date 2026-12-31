# Literature AI model architecture and training infrastructure

Untrained, testable model architecture and bounded training infrastructure for Literature. This package implements authorized observations, per-seat memory, symbolic deduction, belief reconstruction, strategic features, a small Transformer ownership head, a candidate-conditioned actor, a separate centralized critic, and the training modules needed for later supervised learning, optional behavior cloning, MAPPO, and self-play.

It does not generate bulk training datasets, run full training experiments, or integrate with Convex. Random initialization and smoke-test updates do not play Literature strategically.

## Setup

From the repository root:

```bash
cd ml
uv python pin 3.12
uv sync
```

`uv sync` installs the CPU build of PyTorch from the configured PyTorch CPU index, plus PettingZoo and Gymnasium for the training environment adapter.

For a GPU, W&B or Windows commands, see [OBSERVABILITY.md](OBSERVABILITY.md).

## Tests

```bash
cd ml
uv run ruff check .
uv run ruff format --check .
uv run python -m compileall -q literature_ai tests ../evals/models/tests
uv run pytest
uv run python -m literature_ai.data.validate_views <view-directory>
```

`validate_views` checks nested manifests as one dataset, including duplicate decisions, split isolation, nested checksums, portable relative paths and record counts. When `restricted-provenance.json` is present, it also checks the provenance contract, represented games and the integrity binding. Manifest-backed shards need a declared row count and SHA-256 of the decompressed JSONL bytes. A declared empty split block is accepted as an artifact; training loaders still reject a required empty split. The runner makes the same checks, including provenance, before training. It uses the provenance file only for this check. For other uses of `StreamingTrainingViews`, call `validate()` before starting DataLoader workers. After transferring a sealed training bundle, revalidate it on the destination machine:

```bash
cd ml
uv run python -m literature_ai.data.validate_views /path/to/merged-views
```

## Initialize an untrained model

```python
from literature_ai.inference.agent import LiteratureAgent
from literature_ai.models.config import ModelConfig

agent = LiteratureAgent.create(
    seat_id="A1",
    difficulty=100,
    seed=7,
    config=ModelConfig(),
)
reconstruction = agent.observe(observation)
decision = agent.select_action(observation)
agent.save("checkpoints/untrained.pt")
```

`observe` accepts an engine `PlayerObservation` dictionary. The actor is invoked only when the seat is eligible to act. Rating 100 retains every authorized historical event.

## Training runner

The runner requires an explicit stage. Supervised training fails if `datasetPath` is missing. It never generates a dataset.

```bash
cd ml
uv run python -m literature_ai.training.runner --help
uv run python -m literature_ai.training.runner --stage supervised --config configs/training/smoke.json
uv run python -m literature_ai.training.runner --stage mappo --config configs/training/smoke.json
uv run python -m literature_ai.training.runner --stage self_play --config configs/training/smoke.json
uv run python -m literature_ai.training.runner --resume runs/smoke/mappo.pt
uv run python -m literature_ai.training.runner --stage mappo --config configs/training/mappo_cpu_smoke.json
uv run python -m literature_ai.training.evaluation_runner --profile smoke --opponents random-legal heuristic-balanced
uv run python -m literature_ai.training.parallel_benchmark --environments 1 8 16
uv run python -m literature_ai.training.benchmark
```

Supervised and imitation training use the split stored in each record. They train on `train` records and measure on `validation` records, also when every path points to the same full export. `test` records are never used for training or model selection. Evaluate a selected checkpoint on them with `python -m literature_ai.training.heldout`. Views exported before generator `0.6.0` are refused; export them again from the same tables.

CPU smoke defaults live in `configs/training/smoke.json`. Stage configs live under `configs/training/`. Supervised training requires a dataset with at least two games, or an external validation file. Later stages require the preceding checkpoint unless `allowRandomInit` is true. `--device` overrides the configured device. `--set KEY=VALUE` overrides any other field and can be repeated. Resume continues supervised and imitation training from the saved epoch or minibatch, and continues MAPPO or self-play from the next unused rollout seed.

### Data and checkpoint settings

These fields apply to supervised and imitation training:

| Field                  | Default | Meaning                                                                               |
| ---------------------- | ------- | ------------------------------------------------------------------------------------- |
| `maxTrainRecords`      | `null`  | Random sample of the eligible training records, fixed by `seed`; null uses all        |
| `maxValidationRecords` | `null`  | The same for validation records, chosen independently                                 |
| `shuffleBuffer`        | `8192`  | Records held in memory for shuffling, about 8 KB each; `0` keeps the stored order     |
| `dataWorkers`          | `0`     | Processes that read and decode records; they never change the order                   |
| `prefetchChunks`       | `4`     | Chunks of 64 records that each worker prepares ahead                                  |
| `pinMemory`            | `true`  | Copy batches to a GPU from pinned memory; no effect on the CPU                        |
| `checkpointFrequency`  | `1`     | Save after every so many epochs. The last epoch is always saved. MAPPO counts updates |
| `checkpointEverySteps` | `null`  | Also save after every so many optimizer steps within an epoch                         |

Records are streamed from disk. A run first validates the whole export once, and prints how many records it selected. Each epoch then reads the parts again and checks their checksums again. A selection that fits in the shuffle buffer stays in memory after the first epoch.

The order depends only on `seed`, the epoch, `shuffleBuffer` and the selected records. It takes records from four parts at a time, so batches mix games.

### Checkpoints and resuming

| File                                     | Content                                                                    |
| ---------------------------------------- | -------------------------------------------------------------------------- |
| `supervised-latest.pt`                   | State after the last save. Resume from this one                            |
| `supervised.pt`                          | The weights with the lowest validation loss. Start imitation from this one |
| `imitation-latest.pt` and `imitation.pt` | State after the last save, and the finished run with validation results    |

```bash
uv run python -m literature_ai.training.runner --resume runs/pilot/supervised-latest.pt --device cuda
# Train longer than planned, or from a copy of the data in another place:
uv run python -m literature_ai.training.runner --resume runs/pilot/supervised-latest.pt --set supervisedEpochs=12 --set datasetPath=/new/place/views
```

A resumed run ends with the same weights, optimizer state and history as a run that never stopped, on the same machine and software. Resuming is refused when the content of the dataset changed, or when a setting changed that would make it a different run, such as `seed`, `batchSize`, `shuffleBuffer`, the record limits or the learning rates. The checkpoint remembers its device; `--device` changes it, but then the result is no longer identical.

Each file is written beside the old one and then swapped, so an interruption cannot damage a finished checkpoint. With `allowOverwrite` off, a run that would replace existing results stops before it reads any data.

### Recommended settings

| Config                                     | Purpose                                                                                   |
| ------------------------------------------ | ----------------------------------------------------------------------------------------- |
| `configs/training/overfit_256.json`        | 256 records for 60 epochs. `train/epoch_loss` should approach 0; validation is only shown |
| `configs/training/generalization_10k.json` | 10,000 training and 2,000 validation records                                              |
| `configs/training/pilot.json`              | All eligible records in batches of 32, saved every epoch and every 1,000 steps            |

```bash
uv run python -m literature_ai.training.runner --stage supervised --config configs/training/pilot.json --device cuda --set datasetPath=/path/to/views
```

- **Laptop** (RTX 3050 Ti 4 GB, 16 GB RAM): keep `dataWorkers` at 2. That already keeps the GPU busy about 98% of the time. Each worker takes about 500 MB, so 4 workers cost 1 GB more and gain nothing.
- **Kaggle:** not tested. Start with the same files and `--set dataWorkers=2`. If `performance/data_seconds` is a large part of `performance/step_seconds`, try as many workers as there are CPU cores. With enough RAM, a `shuffleBuffer` larger than the dataset gives a full shuffle and reads the files only once. Checkpoints must be under `/kaggle/working` to survive the session.

### Speed and memory

Measured on 2026-12-28 on the laptop, with bounded training on 1,024 real records from throwaway games and an average history of 117 events. "Before" is commit `74d9e86`.

| Measurement                            |      Before |         After |
| -------------------------------------- | ----------: | ------------: |
| GPU step, batch of 8                   |      304 ms |         20 ms |
| GPU step, batch of 32                  |    1,196 ms |         39 ms |
| CPU step, one thread, batch of 8       |      196 ms |        105 ms |
| CPU step, one thread, batch of 32      |    1,011 ms |        691 ms |
| GPU ownership loss, batch of 32        |      596 ms |        1.1 ms |
| Imitation on the GPU, per record       |     24.2 ms |        8.3 ms |
| Imitation on the CPU, per record       |     14.4 ms |        5.4 ms |
| First read, per second                 | 369 records |   945 records |
| First read with 2 workers, per second  |             | 1,677 records |
| Later reads with 2 workers, per second |             | 2,426 records |
| Memory per record held                 |      107 KB |          8 KB |
| Peak GPU memory, batches of 8 and 32   | 124, 287 MB |   128, 296 MB |

Training from the stream with batches of 32 ran at 714 records per second with 2 workers and 405 without. Indexing 35,224 records and filling the buffer added 71 MB to the process. A checkpoint is 6 to 7 MB and takes under 0.1 seconds.

## Production training

The `production` settings add a reusable validation cache, mixed precision, gradient accumulation, learning-rate schedules, budgets, recovery checkpoints, remote backups and imitation validation. [TRAINING_PIPELINE.md](TRAINING_PIPELINE.md) describes them, and [KAGGLE.md](KAGGLE.md) covers running on Kaggle.

```bash
cd ml
uv run python -m literature_ai.data.validation_cache /path/to/merged-views --workers 4
uv run python -m literature_ai.training.runner --stage supervised --config configs/training/pilot.json --set datasetPath=/path/to/merged-views --set production.maxOptimizerSteps=1000
uv run python -m literature_ai.training.runner --stage supervised --resume runs/pilot --set production.maxOptimizerSteps=2000
```

## Logging

Each run writes live metrics to its own folder, `<logDir>/<runId>/`. Weights & Biases is optional and off by default. Turn it on with `--wandb offline` or `--wandb online`. Datasets, checkpoints and hidden cards are never uploaded. [OBSERVABILITY.md](OBSERVABILITY.md) covers setup, metrics and dashboards, and [TRAINING_FOLLOW_UPS.md](TRAINING_FOLLOW_UPS.md) lists known training issues.

## Layout

- `literature_ai/contracts/` typed observation, action, memory, belief, and critic contracts
- `literature_ai/memory/` independent seat memory and forgetting
- `literature_ai/reasoning/` symbolic constraints and belief reconstruction
- `literature_ai/features/` deterministic strategic features
- `literature_ai/models/` Transformer, actor, critic, checkpoints, and the differentiable training interface
- `literature_ai/inference/` integrated agent pipeline
- `literature_ai/environments/` Node engine bridge and PettingZoo adapter
- `literature_ai/data/` dataset contracts, loaders, and collation
- `literature_ai/training/` configs, supervised learning, rewards, rollouts, MAPPO, self-play, and the runner
- `bridge/engine_server.ts` persistent TypeScript engine process. Deals, thinking times and seat order come from the dataset generator's own code
- `configs/` experimental starting configurations
- `notebooks/` Kaggle training notebook

See [docs/AI_IMPLEMENTATION.md](../docs/AI_IMPLEMENTATION.md) for interfaces, tensor shapes, measurements, and remaining limits.
