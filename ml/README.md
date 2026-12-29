# Literature AI model architecture and training infrastructure

Untrained, testable model architecture and bounded training infrastructure for Literature. This package implements authorized observations, per-seat memory, symbolic deduction, belief reconstruction, strategic features, a small Transformer ownership head, a candidate-conditioned actor, a separate centralized critic, and the training modules needed for later supervised learning, optional behavior cloning, MAPPO, and self-play.

It does not generate bulk training datasets, run full training experiments, or integrate with Convex. Random initialization and smoke-test updates do not play Literature strategically.

## Setup

The engine bridge and its tests also need Node 24 and the repository's npm packages. From the repository root:

```bash
npm ci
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

`validate_views` checks nested manifests as one dataset, including duplicate decisions, split isolation, nested checksums, portable relative paths and record counts. When `restricted-provenance.json` is present, it also checks the provenance contract, represented games and the integrity binding. Manifest-backed shards need a declared row count and SHA-256 of the decompressed JSONL bytes. A declared empty split block is accepted as an artifact; training loaders still reject a required empty split. Streaming ingestion validates once, then workers read disjoint files. Call `StreamingTrainingViews.validate()` before starting DataLoader workers. After transferring a sealed training bundle, revalidate it on the destination machine:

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
uv run python -m literature_ai.training.evaluation_runner --profile smoke
uv run python -m literature_ai.training.benchmark
```

Supervised and imitation training use the split stored in each record. They train on `train` records and measure on `validation` records, also when every path points to the same full export. `test` records are never used, and nothing in the runner evaluates on them yet. Views exported before generator `0.6.0` are refused; export them again from the same tables.

CPU smoke defaults live in `configs/training/smoke.json`. Stage configs live under `configs/training/`. Supervised training needs records in both the `train` and `validation` splits, or a `validationDatasetPath`. Imitation needs `demonstrationPath`, and measures validation only when `validationDemonstrationPath` is set. Later stages need `initCheckpoint` from the stage directly before them (supervised, imitation, MAPPO, self-play, joint fine-tuning) unless `allowRandomInit` is true. The stage configs do not set `initCheckpoint`, so add it before use. `--device` overrides the configured device, but is ignored with `--resume`. Supervised and imitation checkpoints are written only when the stage finishes, so resume can extend such a run but not recover an interrupted one. MAPPO and self-play resume from the next unused rollout seed.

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
- `literature_ai/training/` configs, supervised learning, rewards, rollouts, MAPPO, self-play, and the training and evaluation runners
- `literature_ai/evaluation/` parameter counts and latency measurements
- `bridge/engine_server.ts` persistent TypeScript engine process
- `configs/` experimental starting configurations

See [docs/AI_IMPLEMENTATION.md](../docs/AI_IMPLEMENTATION.md) for interfaces, tensor shapes, measurements, and remaining limits.
