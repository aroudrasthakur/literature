import { Worker } from 'node:worker_threads'
import { runSimulationGame } from '../generators/simulations.ts'
import type { SimulationConfig } from '../types.ts'
import type { SimulationGameResult } from '../generators/simulations.ts'

function runSequential(
  seeds: readonly number[],
  config: SimulationConfig,
  shouldStop?: () => boolean,
): SimulationGameResult[] {
  const results: SimulationGameResult[] = []
  for (const seed of seeds) {
    if (shouldStop?.()) break
    results.push(runSimulationGame(seed, config))
  }
  return results
}

export async function runSimulationsConcurrent(
  seeds: readonly number[],
  config: SimulationConfig,
  concurrency: number,
  shouldStop?: () => boolean,
): Promise<SimulationGameResult[]> {
  if (seeds.length === 0) return []
  if (concurrency <= 1 || seeds.length === 1) {
    return runSequential(seeds, config, shouldStop)
  }

  const workerUrl = new URL('../workers/simulation-worker.ts', import.meta.url)
  const results: SimulationGameResult[] = new Array(seeds.length)
  let next = 0
  let failed = false

  async function runWorker(): Promise<void> {
    let worker: Worker
    try {
      worker = new Worker(workerUrl, {
        execArgv: ['--experimental-strip-types'],
      })
    } catch {
      failed = true
      return
    }
    try {
      while (next < seeds.length) {
        if (shouldStop?.()) return
        const index = next
        next += 1
        const seed = seeds[index]
        const result = await new Promise<SimulationGameResult>(
          (resolve, reject) => {
            const onMessage = (message: SimulationGameResult) => {
              worker.off('error', onError)
              resolve(message)
            }
            const onError = (error: Error) => {
              worker.off('message', onMessage)
              reject(error)
            }
            worker.once('message', onMessage)
            worker.once('error', onError)
            worker.postMessage({ seed, config })
          },
        )
        results[index] = result
      }
    } finally {
      await worker.terminate()
    }
  }

  try {
    await Promise.all(
      Array.from({ length: Math.min(concurrency, seeds.length) }, runWorker),
    )
  } catch {
    failed = true
  }

  if (failed || results.some((result) => result === undefined)) {
    return runSequential(seeds, config, shouldStop)
  }
  return results
}
