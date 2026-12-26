import { Worker } from 'node:worker_threads'
import {
  runSimulationGame,
  type SimulationGameResult,
} from '../generators/simulations.ts'
import type { SimulationConfig } from '../types.ts'

export type SimulationStopKind = 'cancelled' | 'unexecuted'

export type SimulationPoolOptions = {
  readonly shouldStop?: () => boolean
  readonly stopKind?: () => SimulationStopKind
  readonly onResult?: (result: SimulationGameResult) => void
  readonly failFast?: boolean
  readonly workerUrl?: URL
  readonly workerTimeoutMs?: number
}

export type SimulationPoolResult = {
  readonly results: SimulationGameResult[]
  readonly cancelled: number
  readonly unexecuted: number
  readonly workerFailures: number
}

function placeholder(seed: number): SimulationGameResult {
  return {
    seed,
    status: 'cancelled',
    reason: 'cancelled',
    winner: null,
    transitions: 0,
    violations: 0,
  }
}

function currentStopKind(options: SimulationPoolOptions): SimulationStopKind {
  return options.stopKind?.() ?? 'cancelled'
}

function runSequential(
  seeds: readonly number[],
  config: SimulationConfig,
  options: SimulationPoolOptions,
): SimulationPoolResult {
  const results: SimulationGameResult[] = []
  let cancelled = 0
  let unexecuted = 0
  let stopped = false
  for (const seed of seeds) {
    if (stopped || options.shouldStop?.()) {
      stopped = true
      if (currentStopKind(options) === 'unexecuted') unexecuted += 1
      else cancelled += 1
      continue
    }
    const result = runSimulationGame(seed, config)
    results.push(result)
    options.onResult?.(result)
    if (
      options.failFast &&
      (result.status === 'failed' || result.status === 'truncated')
    ) {
      stopped = true
    }
  }
  return { results, cancelled, unexecuted, workerFailures: 0 }
}

async function runOneWorkerGame(
  worker: Worker,
  seed: number,
  config: SimulationConfig,
  timeoutMs: number,
): Promise<SimulationGameResult> {
  return await new Promise<SimulationGameResult>((resolve, reject) => {
    const timer = setTimeout(() => {
      cleanup()
      void worker.terminate()
      reject(new Error(`simulation worker timed out for seed ${seed}`))
    }, timeoutMs)
    const onMessage = (message: SimulationGameResult) => {
      cleanup()
      resolve(message)
    }
    const onError = (error: Error) => {
      cleanup()
      reject(error)
    }
    const onExit = (code: number) => {
      cleanup()
      reject(new Error(`simulation worker exited with code ${code}`))
    }
    const cleanup = () => {
      clearTimeout(timer)
      worker.off('message', onMessage)
      worker.off('error', onError)
      worker.off('exit', onExit)
    }
    worker.on('message', onMessage)
    worker.on('error', onError)
    worker.on('exit', onExit)
    worker.postMessage({ seed, config })
  })
}

export async function runSimulationsConcurrent(
  seeds: readonly number[],
  config: SimulationConfig,
  concurrency: number,
  shouldStopOrOptions?: (() => boolean) | SimulationPoolOptions,
): Promise<SimulationPoolResult> {
  const options: SimulationPoolOptions =
    typeof shouldStopOrOptions === 'function'
      ? { shouldStop: shouldStopOrOptions }
      : (shouldStopOrOptions ?? {})
  if (seeds.length === 0) {
    return { results: [], cancelled: 0, unexecuted: 0, workerFailures: 0 }
  }
  if (options.shouldStop?.()) {
    const kind = currentStopKind(options)
    return {
      results: [],
      cancelled: kind === 'cancelled' ? seeds.length : 0,
      unexecuted: kind === 'unexecuted' ? seeds.length : 0,
      workerFailures: 0,
    }
  }
  if (concurrency <= 1 || seeds.length === 1) {
    return runSequential(seeds, config, options)
  }

  const workerUrl =
    options.workerUrl ??
    new URL('../workers/simulation-worker.ts', import.meta.url)
  const timeoutMs = options.workerTimeoutMs ?? 30_000
  const completed = new Map<number, SimulationGameResult>()
  let next = 0
  let workerFailures = 0
  let failFastStop = false
  const workers: Worker[] = []

  async function terminateAll(): Promise<void> {
    await Promise.all(
      workers.map(async (worker) => {
        try {
          await worker.terminate()
        } catch {
          // Worker already exited.
        }
      }),
    )
  }

  function stopping(): boolean {
    return failFastStop || Boolean(options.shouldStop?.())
  }

  async function runWorker(): Promise<void> {
    let worker: Worker
    try {
      worker = new Worker(workerUrl, {
        execArgv: ['--experimental-strip-types'],
      })
      workers.push(worker)
    } catch {
      workerFailures += 1
      return
    }
    try {
      while (next < seeds.length) {
        if (stopping()) return
        const index = next
        next += 1
        const seed = seeds[index]
        if (seed === undefined) return
        try {
          const result = await runOneWorkerGame(worker, seed, config, timeoutMs)
          if (!completed.has(seed)) {
            completed.set(seed, result)
            options.onResult?.(result)
            if (
              options.failFast &&
              (result.status === 'failed' || result.status === 'truncated')
            ) {
              failFastStop = true
            }
          }
        } catch {
          workerFailures += 1
          if (!completed.has(seed) && !stopping()) {
            const fallback = runSimulationGame(seed, config)
            completed.set(seed, fallback)
            options.onResult?.(fallback)
            if (
              options.failFast &&
              (fallback.status === 'failed' || fallback.status === 'truncated')
            ) {
              failFastStop = true
            }
          }
          try {
            await worker.terminate()
          } catch {
            // Ignore terminate failures after a crash.
          }
          try {
            worker = new Worker(workerUrl, {
              execArgv: ['--experimental-strip-types'],
            })
            workers.push(worker)
          } catch {
            workerFailures += 1
            return
          }
        }
      }
    } finally {
      try {
        await worker.terminate()
      } catch {
        // Worker already exited.
      }
    }
  }

  try {
    await Promise.all(
      Array.from({ length: Math.min(concurrency, seeds.length) }, runWorker),
    )
  } finally {
    await terminateAll()
  }

  const missing = seeds.filter((seed) => !completed.has(seed))
  if (missing.length > 0 && !stopping()) {
    for (const seed of missing) {
      if (stopping()) break
      const fallback = runSimulationGame(seed, config)
      completed.set(seed, fallback)
      options.onResult?.(fallback)
      if (
        options.failFast &&
        (fallback.status === 'failed' || fallback.status === 'truncated')
      ) {
        failFastStop = true
      }
    }
  }

  const results = seeds
    .filter((seed) => completed.has(seed))
    .map((seed) => completed.get(seed) as SimulationGameResult)
  const remaining = seeds.length - results.length
  const kind = stopping() ? currentStopKind(options) : 'unexecuted'
  return {
    results,
    cancelled: kind === 'cancelled' ? remaining : 0,
    unexecuted: kind === 'unexecuted' ? remaining : 0,
    workerFailures,
  }
}

export function cancelledResult(seed: number): SimulationGameResult {
  return placeholder(seed)
}
