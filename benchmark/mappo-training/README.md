# MAPPO training speed

This page covers one game at a time. [mappo-parallel](../mappo-parallel/README.md) measures many games side by side.

Measured on 2026-12-30 on one laptop: Core i7-11370H, 16 GB RAM, RTX 3050 Ti with 4 GB, Windows 11, four CPU threads. Both versions played the same three complete games (755 decisions) with the default model, random starting weights, four PPO epochs and minibatches of 64. They made the same number of decisions and reached the same losses.

The baseline is the corrected training code before any speed work. The code before the corrections cannot be compared, because it could not finish a game and did not run on CUDA.

| Measurement                | CPU before | CPU after | Change | CUDA before | CUDA after | Change |
| -------------------------- | ---------- | --------- | ------ | ----------- | ---------- | ------ |
| Decisions per second       | 5.18       | 42.23     | +715%  | 4.09        | 50.44      | +1133% |
| Transitions per second     | 5.20       | 42.39     | +715%  | 4.11        | 50.64      | +1133% |
| Games per minute           | 1.23       | 10.07     | +715%  | 0.98        | 12.02      | +1133% |
| Rollout seconds per game   | 27.99      | 4.01      | -86%   | 29.74       | 4.30       | -86%   |
| PPO seconds per game       | 20.61      | 1.95      | -91%   | 31.79       | 0.69       | -98%   |
| PPO samples per second     | 49         | 516       | +956%  | 32          | 1,466      | +4528% |
| Process CPU, mean          | 381%       | 366%      |        | 92%         | 148%       |        |
| GPU use, mean              |            |           |        | 30%         | 12%        |        |
| Process RAM, peak          | 688 MB     | 978 MB    | +42%   | 1,563 MB    | 1,647 MB   | +5%    |
| GPU memory, peak allocated |            |           |        | 99 MB       | 301 MB     | +203%  |

RAM and GPU memory went up because decisions are now encoded many at a time. `ENCODING_TOKENS` in `policy_batch.py` limits this. Saving a checkpoint takes about 0.1 s and 4 MB, as before.

## Each step

Average seconds per game over the first two games, with each step added to the one above it.

| Step                                     | CPU rollout | CPU PPO | CUDA rollout | CUDA PPO |
| ---------------------------------------- | ----------- | ------- | ------------ | -------- |
| Baseline                                 | 27.74       | 19.75   | 28.97        | 30.78    |
| Encode each decision once                | 4.76        | 20.51   | 4.93         | 32.16    |
| Keep the outputs of the frozen encoder   | 5.01        | 7.01    | 4.71         | 9.08     |
| Score minibatches in one pass            | 4.62        | 2.30    | 4.27         | 0.71     |
| Critic values together, smaller encoding | 3.83        | 1.96    | 4.15         | 0.68     |

Differences below about 10% are within the noise of two games.

## Where the time goes now

One profiled game with 264 decisions on CUDA. The timers wait for the GPU, so it runs slower than the games above.

| Part                      | Calls before | Calls after | Seconds before | Seconds after |
| ------------------------- | ------------ | ----------- | -------------- | ------------- |
| Rollout, total            |              |             | 34.09          | 4.68          |
| Transformer in the game   | 2,106        | 264         | 13.27          | 1.52          |
| Actor in the game         | 264          | 264         | 0.66           | 0.66          |
| Engine bridge, with JSON  | 2,373        | 795         | 4.72           | 1.03          |
| PPO, total                |              |             | 35.89          | 0.89          |
| Transformer in the update | 1,320        | 7           | 7.60           | 0.33          |

The rollout is now 84% of the time. The rest of it is Python work: checking inputs, building the history arrays and moving small tensors.

Scoring decisions together would help next, but one game offers only one decision at a time:

| Decisions in one pass | CPU per second | CUDA per second |
| --------------------- | -------------- | --------------- |
| 1                     | 163            | 116             |
| 6                     | 317            | 593             |
| 32                    | 386            | 3,101           |
| 64                    | 351            | 3,884           |

The bridge takes 1.03 s of a 4.68 s rollout, and that includes JSON and building the player's view. Even an engine that took no time would make rollouts at most 1.3 times faster, so a rewrite in Rust is not worthwhile yet. Playing several games side by side is the better next step.

## Run it again

```bash
cd ml
python -m literature_ai.training.mappo_benchmark --device cuda --output result.json
```

`--games`, `--epochs`, `--batch-size`, `--decisions` and `--model` change the workload, and `--no-profile` skips the profiled game. The JSON files beside this page hold the full results.
