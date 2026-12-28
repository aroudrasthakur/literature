/**
 * Plays games on one or more threads and delivers them in game order, so the
 * output does not depend on the worker count or on scheduling.
 */
import { Worker } from 'node:worker_threads'
import type { GameRequest } from './game.ts'
import { serializeGame } from './serialize.ts'
import type { SerializedGame } from './serialize.ts'

export type GameSink = (game: SerializedGame) => Promise<void> | void

export async function playGames(
  shared: Omit<GameRequest, 'gameIndex'>,
  workers: number,
  sink: GameSink,
  firstGame = 0,
): Promise<void> {
  const total = shared.config.games
  if (!Number.isInteger(workers) || workers < 1 || workers > 64) {
    throw new Error('workers must be from 1 to 64')
  }
  if (!Number.isInteger(firstGame) || firstGame < 0) {
    throw new Error('firstGame must be a nonnegative integer')
  }
  const end = firstGame + total
  if (workers === 1) {
    for (let gameIndex = firstGame; gameIndex < end; gameIndex += 1) {
      await sink(serializeGame({ ...shared, gameIndex }))
    }
    return
  }

  // Limits how far workers may run ahead of the oldest undelivered game.
  const window = workers * 4
  const pending = new Map<number, SerializedGame>()
  const idle: Worker[] = []
  const pool: Worker[] = []
  let next = firstGame
  let delivered = firstGame

  await new Promise<void>((resolve, reject) => {
    let writing = Promise.resolve()
    let failed = false
    const fail = (error: unknown) => {
      failed = true
      reject(error)
    }

    function dispatch(worker: Worker): void {
      if (next < end && next < delivered + window) {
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
        if (delivered === end) resolve()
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
        if (delivered < end && code !== 0) {
          fail(new Error(`Game worker exited with code ${code}`))
        }
      })
      dispatch(worker)
    }
  }).finally(() => Promise.all(pool.map((worker) => worker.terminate())))
}
