/**
 * Fixed-seed coverage experiment for clustered-paired/1.
 * Thresholds and seeds are not tuned to obtain a passing result.
 */
import { writeFileSync } from 'node:fs'
import { estimateClusteredComparison } from './src/scenarios/stats.ts'
import type { PairedReplicate } from './src/scenarios/stats.ts'

function lcg(seed: number): () => number {
  let state = seed >>> 0
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0
    return state / 2 ** 32
  }
}

function drawDifference(random: () => number, mean: number): number {
  const win = random() < (mean + 1) / 2
  return win ? 1 : -1
}

function trial(
  random: () => number,
  mean: number,
  worlds: number,
  replicates: number,
): {
  covered: boolean
  supported: boolean
  harmful: boolean
} {
  const pairs: PairedReplicate[] = []
  for (let worldIndex = 0; worldIndex < worlds; worldIndex += 1) {
    for (let replicate = 0; replicate < replicates; replicate += 1) {
      pairs.push({
        worldIndex,
        replicate,
        difference: drawDifference(random, mean),
      })
    }
  }
  const estimate = estimateClusteredComparison({
    worlds,
    replicates,
    candidateCount: 1,
    pairs,
  })
  const interval = estimate.interval
  return {
    covered: interval !== null && interval[0] <= mean && interval[1] >= mean,
    supported: estimate.classification === 'supported',
    harmful: estimate.classification === 'harmful',
  }
}

function run(mean: number, seed: number, trials: number) {
  const random = lcg(seed)
  let covered = 0
  let supported = 0
  let harmful = 0
  let classified = 0
  for (let index = 0; index < trials; index += 1) {
    const result = trial(random, mean, 4, 4)
    if (result.covered) covered += 1
    if (result.supported) supported += 1
    if (result.harmful) harmful += 1
    classified += 1
  }
  return {
    mean,
    seed,
    trials,
    worlds: 4,
    replicates: 4,
    coverage: covered / classified,
    supportedRate: supported / classified,
    harmfulRate: harmful / classified,
    falsePositiveRate:
      mean === 0 ? (supported + harmful) / classified : undefined,
  }
}

const report = {
  estimatorVersion: 'clustered-paired/1',
  note: 'Bernoulli paired differences with known means. Coverage is empirical, not a calibrated guarantee. Seeds were fixed before the run.',
  experiments: [
    run(0, 20261228, 400),
    run(0.5, 20261229, 400),
    run(-0.5, 20261230, 400),
  ],
}

writeFileSync(
  'benchmark/pre-phase-6-stats-coverage.json',
  `${JSON.stringify(report, null, 2)}\n`,
)
console.log(JSON.stringify(report, null, 2))
