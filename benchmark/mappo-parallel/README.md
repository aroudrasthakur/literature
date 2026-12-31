# Parallel MAPPO speed

Measured on 2026-12-30 on one laptop: Core i7-11370H with 8 threads, 16 GB RAM, RTX 3050 Ti with 4 GB, Windows 11, four CPU threads for PyTorch. All runs played complete games with the default model, random starting weights and four PPO epochs. Nothing here was measured on Kaggle.

"Phase 3" is commit `09f3818`, measured again on the same day before and after each sweep. It was faster than in its [first measurement](../mappo-training/README.md) (50 decisions per second on CUDA and 42 on CPU), so the gains below are smaller than a comparison with that page would suggest.

## Result

- **CUDA:** 193 decisions per second with 16 environments, against 70 for Phase 3 (+174%). Rollouts alone went from 83 to 261 (+214%).
- **CPU:** 102 against 66 (+54%). Rollouts alone went from 101 to 196 (+93%).
- Most of the gain is there by 8 environments, and more than 16 add little.
- **For an update of 32 games, use 32 environments** on this laptop. See [the same update](#the-same-update-with-different-environments).

## CUDA

Two engine processes (one for a single environment), minibatches of 64, two repeats after a warm-up.

| Environments | Games | Decisions/s | Against Phase 3 | Transitions/s | Games/min | Rollout decisions/s | Against Phase 3 | PPO samples/s | Mean batch |
| ------------ | ----- | ----------- | --------------- | ------------- | --------- | ------------------- | --------------- | ------------- | ---------- |
| Phase 3      | 4     | 70.3        |                 | 70.5          | 16.9      | 83.2                |                 | 1,817         | 1          |
| 1            | 4     | 73.3        | +3.0 (+4%)      | 73.5          | 17.6      | 83.2                | 0%              | 2,457         | 1.0        |
| 2            | 4     | 119.7       | +49 (+70%)      | 120.0         | 28.8      | 146.0               | +75%            | 2,650         | 2.0        |
| 4            | 4     | 150.6       | +80 (+114%)     | 151.1         | 36.2      | 196.2               | +136%           | 2,595         | 3.8        |
| 8            | 8     | 169.8       | +99 (+141%)     | 170.2         | 41.8      | 225.0               | +170%           | 2,771         | 7.4        |
| 16           | 16    | 192.6       | +122 (+174%)    | 193.0         | 48.2      | 261.5               | +214%           | 2,925         | 12.7       |
| 32           | 32    | 175.0       | +105 (+149%)    | 175.2         | 41.8      | 229.8               | +176%           | 2,932         | 15.6       |
| 64           | 64    | 178.8       | +109 (+154%)    | 179.1         | 43.2      | 241.3               | +190%           | 2,766         | 30.8       |

| Environments | Rollout s/game | PPO s/game | Process CPU | Machine CPU | GPU use | Peak RAM, Python + engines | Peak GPU memory |
| ------------ | -------------- | ---------- | ----------- | ----------- | ------- | -------------------------- | --------------- |
| Phase 3      | 3.00           | 0.55       | 166%        |             | 12%     | 1,661 MB                   | 301 MB          |
| 1            | 3.00           | 0.41       | 140%        | 42%         | 22%     | 1,789 + 80 MB              | 521 MB          |
| 2            | 1.71           | 0.38       | 155%        | 38%         | 27%     | 1,786 + 156 MB             | 521 MB          |
| 4            | 1.27           | 0.39       | 155%        | 39%         | 22%     | 1,783 + 156 MB             | 521 MB          |
| 8            | 1.08           | 0.35       | 152%        | 46%         | 27%     | 1,849 + 194 MB             | 567 MB          |
| 16           | 0.92           | 0.33       | 144%        | 37%         | 30%     | 1,938 + 266 MB             | 654 MB          |
| 32           | 1.09           | 0.34       | 130%        | 37%         | 31%     | 2,233 + 434 MB             | 821 MB          |
| 64           | 1.03           | 0.36       | 147%        | 39%         | 29%     | 4,176 + 508 MB             | 1,293 MB        |

100% process CPU is one thread. Each count played its own set of games, and those differ in length, so differences of about 10% between counts are not reliable. The comparison below removes that effect.

## CPU

| Environments | Decisions/s | Against Phase 3 | Games/min | Rollout decisions/s | Against Phase 3 | PPO samples/s | Peak RAM, Python + engines |
| ------------ | ----------- | --------------- | --------- | ------------------- | --------------- | ------------- | -------------------------- |
| Phase 3      | 66.3        |                 | 15.9      | 101.3               |                 | 767           | 1,007 MB                   |
| 1            | 71.1        | +5 (+7%)        | 17.1      | 107.4               | +6%             | 841           | 1,281 + 82 MB              |
| 2            | 82.9        | +17 (+25%)      | 19.9      | 139.0               | +37%            | 821           | 1,337 + 156 MB             |
| 4            | 93.8        | +27 (+41%)      | 22.5      | 165.1               | +63%            | 868           | 1,348 + 157 MB             |
| 8            | 100.4       | +34 (+51%)      | 24.7      | 188.4               | +86%            | 859           | 1,459 + 194 MB             |
| 16           | 102.1       | +36 (+54%)      | 25.6      | 195.7               | +93%            | 854           | 1,870 + 265 MB             |
| 32           | 95.2        | +29 (+44%)      | 22.8      | 178.0               | +76%            | 820           | 2,184 + 436 MB             |
| 64           | 95.4        | +29 (+44%)      | 23.1      | 180.4               | +78%            | 811           | 3,247 + 508 MB             |

On a CPU the PPO update takes about half of the time, and parallel games do not make it faster.

## The same update with different environments

The same 32 games on CUDA with minibatches of 512, as in the Kaggle configurations. This is the fairest comparison for choosing the setting.

| Environments | Decisions/s, two repeats | Rollout decisions/s | Mean batch | Games/min | Engine RAM |
| ------------ | ------------------------ | ------------------- | ---------- | --------- | ---------- |
| 8            | 175 (171 to 180)         | 202                 | 6.0        | 41.9      | 270 MB     |
| 16           | 195 (194 to 196)         | 228                 | 10.3       | 46.6      | 316 MB     |
| 32           | 204 (204 to 205)         | 240                 | 15.6       | 48.8      | 458 MB     |

The mean batch is only half of the environments, because the games end at different times and the last ones play almost alone.

## Engine processes

Decisions per second on CUDA with minibatches of 256.

| Environments | 1 process | 2 processes | 4 processes |
| ------------ | --------- | ----------- | ----------- |
| 16           | 203       | 231         | 239         |
| 32           | 187       | 201         | 208         |
| 64           | 181       | 206         | 213         |

Two processes gain 7% to 14% over one. Four gain another 3% on this CPU and need up to 360 MB more RAM.

## Where the time goes

| Engine alone, without a model | Decisions/s (CUDA run, CPU run) |
| ----------------------------- | ------------------------------- |
| 1 environment, 1 process      | 541, 564                        |
| 8 environments, 1 process     | 781, 847                        |
| 32 environments, 1 process    | 1,275, 1,291                    |
| 32 environments, 2 processes  | 1,769, 1,822                    |
| 32 environments, 4 processes  | 2,018, 2,084                    |

- One decision takes about 4 ms in a rollout with 16 environments. Waiting for the engines takes 1.2 ms of it and the model 1.4 ms. The rest is Python work, mostly checking and encoding the answers.
- Parsing the JSON of one answer (14 to 32 KB) takes 0.12 to 0.28 ms. Opening a game takes 1 to 3 ms, and saving a checkpoint 0.06 to 0.09 s for 4 MB.
- The GPU is used about 30%. A faster GPU alone would therefore help little.
- The engine can deliver about seven times more decisions than a rollout uses, so a rewrite in Rust is still not worthwhile. Encoding in the engine processes would help more.

## Value normalization

Six whole training runs on CUDA: each scale twice, from the same two random starts, with eight updates of 16 games and the learning rates of the Kaggle configurations. The table shows the last update, first run and second run.

| `valueNormalization`   | Explained variance | Critic gradient norm | Critic updates clipped at 0.5 | Advantage deviation | Approximate KL | PPO clip fraction |
| ---------------------- | ------------------ | -------------------- | ----------------------------- | ------------------- | -------------- | ----------------- |
| `none`, the default    | 0.27, 0.31         | 96, 128              | practically all               | 30.8, 31.5          | 0.002, 0.003   | 0.05, 0.02        |
| `fixed` with scale 100 | 0.71, 0.81         | 0.06, 0.05           | none on average               | 33.9, 30.4          | 0.005, 0.003   | 0.04, 0.02        |
| `running`              | 0.80, 0.81         | 0.32, 0.25           | few                           | 30.2, 31.4          | 0.004, 0.004   | 0.05, 0.03        |

With either scale the critic explained the returns of new games much sooner, and it did so in both runs. The two scales did about equally well. The Kaggle configurations use `fixed`, because it does not change during training. The default stays `none`, so existing configurations behave as before.

The evidence has limits:

- **Fitting only the critic was not conclusive.** Trained repeatedly on the same 64 games and tested on 32 others, with full returns as the target, no variant explained more than 18% of the variance. The best value came from `none`, and all of them soon overfitted.
- **Explained variance flatters the critic.** The returns are partly made of the critic's own estimates.
- **No effect on playing strength was measured.** Eight updates from random weights are far too few for that. Actor gradients, entropy, KL and clipping were similar in all runs.

## Run it again

```bash
cd ml
python -m literature_ai.training.parallel_benchmark --device cuda --output sweep.json
python -m literature_ai.training.parallel_benchmark --device cuda --batch-size 512 --games 32 --environments 8 16 32 --no-bridge
```

The JSON files beside this page hold the full results.
