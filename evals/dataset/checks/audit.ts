/** Runs the isolation audit on several threads, split by game. */
import { once } from 'node:events'
import { Worker } from 'node:worker_threads'
import type { GenerationConfig, Versions } from '@literature/simulator'
import { mergeReports } from './isolation.ts'
import type { IsolationReport } from './isolation.ts'

export interface AuditPart {
  readonly masterSeed: string
  readonly config: GenerationConfig
  readonly versions: Versions
  readonly gameIndices: readonly number[]
  readonly probesPerGame: number
}

export async function auditInParallel(
  request: Omit<AuditPart, 'gameIndices'>,
  workers: number,
): Promise<IsolationReport> {
  const indices = Array.from({ length: request.config.games }, (_, i) => i)
  const parts = Array.from({ length: workers }, (_, part) =>
    indices.filter((index) => index % workers === part),
  ).filter((part) => part.length > 0)
  const reports = await Promise.all(
    parts.map(async (gameIndices) => {
      const thread = new Worker(new URL('./audit-worker.ts', import.meta.url), {
        workerData: { ...request, gameIndices },
      })
      // `once` rejects if the thread fails first.
      const [report] = await once(thread, 'message')
      await thread.terminate()
      return report as IsolationReport
    }),
  )
  return mergeReports(reports)
}
