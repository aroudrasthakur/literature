/**
 * Plays games on one or more threads and delivers them in game order, so the
 * output does not depend on the worker count or on scheduling.
 */
import { Worker } from 'node:worker_threads'
import { canonicalJson } from '../record/canonical.ts'
import { playGame } from './game.ts'
import type { GameRequest, GameSummary } from './game.ts'

export interface SerializedGame {
  /** Canonical JSON of the replay row. */
  readonly line: string
  readonly summary: GameSummary
}

export type GameSink = (game: SerializedGame) => Promise<void> | void

export async function playGames(
  shared: Omit<GameRequest, 'gameIndex'>,
  workers: number,
  sink: GameSink,
): Promise<void> {
  const total = shared.config.games
  if (!Number.isInteger(workers) || workers < 1 || workers > 64) {
    throw new Error('workers must be from 1 to 64')
  }
  if (workers === 1) {
    for (let gameIndex = 0; gameIndex < total; gameIndex += 1) {
      const { replay, summary } = playGame({ ...shared, gameIndex })
      await sink({ line: canonicalJson(replay), summary })
    }
    return
  }

  // Limits how far workers may run ahead of the oldest undelivered game.
  const window = workers * 4
  const pending = new Map<number, SerializedGame>()
  const idle: Worker[] = []
  const pool: Worker[] = []
  let next = 0
  let delivered = 0

  await new Promise<void>((resolve, reject) => {
    let writing = Promise.resolve()
    let failed = false
    const fail = (error: unknown) => {
      failed = true
      reject(error)
    }

    function dispatch(worker: Worker): void {
      if (next < total && next < delivered + window) {
        worker.postMessage(next)
        next += 1
      } else {
        idle.push(worker)
      }
    }

    async function flush(): Promise<void> {
      for (;;) {
        const game = pending.get(delivered)
        if (!game || failed) return
        pending.delete(delivered)
        await sink(game)
        delivered += 1
        idle.splice(0).forEach(dispatch)
        if (delivered === total) resolve()
      }
    }

    for (let index = 0; index < Math.min(workers, total); index += 1) {
      const worker = new Worker(new URL('./worker.ts', import.meta.url), {
        workerData: shared,
      })
      pool.push(worker)
      worker.on('message', (game: SerializedGame) => {
        pending.set(game.summary.gameIndex, game)
        dispatch(worker)
        writing = writing.then(flush).catch(fail)
      })
      // A crashed worker fails the run: a dataset must not silently lose games.
      worker.on('error', fail)
      worker.on('exit', (code) => {
        if (delivered < total && code !== 0) {
          fail(new Error(`Game worker exited with code ${code}`))
        }
      })
      dispatch(worker)
    }
  }).finally(() => Promise.all(pool.map((worker) => worker.terminate())))
}
