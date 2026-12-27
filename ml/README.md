# Literature AI model architecture

Untrained, testable model architecture for Literature. This package implements authorized observations, per-seat memory, symbolic deduction, belief reconstruction, strategic features, a small Transformer ownership head, a candidate-conditioned actor, and a separate centralized critic.

It does not generate training datasets, train a policy, or integrate with Convex. Random initialization does not play Literature strategically.

## Setup

From the repository root:

```bash
cd ml
uv python pin 3.12
uv sync
```

`uv sync` installs the CPU build of PyTorch from the configured PyTorch CPU index.

## Tests

```bash
cd ml
uv run ruff check .
uv run ruff format --check .
uv run python -m compileall -q literature_ai tests ../evals/models/tests
uv run pytest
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

## Layout

- `literature_ai/contracts/` typed observation, action, memory, belief, and critic contracts
- `literature_ai/memory/` independent seat memory and forgetting
- `literature_ai/reasoning/` symbolic constraints and belief reconstruction
- `literature_ai/features/` deterministic strategic features
- `literature_ai/models/` Transformer, actor, critic, and checkpoints
- `literature_ai/inference/` integrated agent pipeline
- `configs/` experimental starting configurations

See [docs/AI_IMPLEMENTATION.md](../docs/AI_IMPLEMENTATION.md) for interfaces, tensor shapes, measurements, and remaining limits.
