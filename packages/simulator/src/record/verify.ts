/**
 * Checks a dataset directory without trusting it: replays every game, rebuilds
 * every table from the replays, validates every row, and checks the splits.
 */
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { Worker } from 'node:worker_threads'
import { shardCountOf, shardPath } from '../loader/read.ts'
import type { PublicManifest } from '../runner/generate.ts'
import { collectVersions } from '../version.ts'
import { DATASET_SCHEMA, TABLE_NAMES } from './schema.ts'
import type { TableName } from './schema.ts'
import { verifyShard } from './verify-shard.ts'
import type {
  DealEntry,
  ShardReport,
  ShardRequest,
  TableStats,
} from './verify-shard.ts'

export interface VerifyReport {
  readonly games: number
  readonly verified: number
  readonly decisionsLoaded: number
  readonly tables: Readonly<Record<TableName, TableStats>>
  readonly gamesBySplit: Readonly<Record<string, number>>
  readonly distinctDeals: number
  readonly deals: readonly DealEntry[]
  readonly failures: readonly string[]
  /** False when the installed engine differs from the one that generated. */
  readonly engineMatches: boolean
}

export interface VerifyOptions {
  readonly gameId?: string
  readonly workers?: number
}

let datasetReplayPasses = 0

export function resetDatasetReplayPasses(): void {
  datasetReplayPasses = 0
}

export function countDatasetReplayPasses(): number {
  return datasetReplayPasses
}

/**
 * Deal groups, identical games, rotations and team swaps that appear in more
 * than one split. Stored splits stay authoritative: a conflict is reported,
 * never repaired by moving a game.
 */
export function splitConflicts(games: readonly DealEntry[]): string[] {
  const failures: string[] = []
  const gamesSeen = new Map<string, string>()
  for (const game of games) {
    if (!game.dealGroupId) {
      failures.push(`${game.gameId || 'unknown game'}: missing dealGroupId`)
    }
    const previousGame = gamesSeen.get(game.gameId)
    if (previousGame !== undefined) {
      failures.push(`duplicate game ${game.gameId}`)
      if (previousGame !== game.split) {
        failures.push(
          `game ${game.gameId} is in both ${previousGame} and ${game.split}`,
        )
      }
    }
    gamesSeen.set(game.gameId, game.split)
  }
  for (const key of ['dealGroupId', 'fingerprint', 'relatedDealKey'] as const) {
    const seen = new Map<string, string>()
    for (const game of games) {
      const value = game[key]
      if (!value) continue
      const split = seen.get(value)
      if (split !== undefined && split !== game.split) {
        failures.push(`one ${key} is in both ${split} and ${game.split}`)
      }
      seen.set(value, game.split)
    }
  }
  return failures
}

async function checkShards(
  shared: Omit<ShardRequest, 'shard'>,
  shards: number,
  workers: number,
): Promise<ShardReport[]> {
  const reports: ShardReport[] = []
  let next = 0
  if (workers === 1) {
    for (; next < shards; next += 1) {
      reports.push(await verifyShard({ ...shared, shard: next }))
    }
    return reports
  }
  const threads = Array.from(
    { length: Math.min(workers, shards) },
    () =>
      new Worker(new URL('./verify-worker.ts', import.meta.url), {
        workerData: shared,
      }),
  )
  try {
    await Promise.all(
      threads.map(
        (thread) =>
          new Promise<void>((resolve, reject) => {
            let shard = -1
            const start = () => {
              if (next >= shards) return resolve()
              shard = next
              next += 1
              thread.postMessage(shard)
            }
            thread.on('error', reject)
            thread.on('exit', () => reject(new Error('A worker stopped')))
            thread.on('message', (report: ShardReport) => {
              reports[shard] = report
              start()
            })
            start()
          }),
      ),
    )
  } finally {
    await Promise.all(threads.map((thread) => thread.terminate()))
  }
  return reports
}

export async function verifyDataset(
  directory: string,
  { gameId, workers = 1 }: VerifyOptions = {},
): Promise<VerifyReport> {
  if (!Number.isInteger(workers) || workers < 1 || workers > 64) {
    throw new Error('workers must be from 1 to 64')
  }
  datasetReplayPasses += 1
  // The manifest is written last, so without it generation did not finish.
  if (!existsSync(join(directory, 'manifest.json'))) {
    throw new Error('The dataset has no manifest: it is incomplete')
  }
  const manifest = JSON.parse(
    readFileSync(join(directory, 'manifest.json'), 'utf8'),
  ) as PublicManifest
  const { config } = JSON.parse(
    readFileSync(join(directory, 'restricted/manifest.json'), 'utf8'),
  ) as { config: { splitSalt: string } }

  const failures: string[] = []
  if (manifest.schemaVersion === 'literature-dataset/1') {
    failures.push(
      'manifest is literature-dataset/1; this reader expects literature-dataset/2',
    )
  } else if (manifest.schemaVersion !== DATASET_SCHEMA) {
    failures.push(`manifest is not ${DATASET_SCHEMA}`)
  }
  const shards = shardCountOf(directory)
  const expected = TABLE_NAMES.flatMap((table) =>
    Array.from({ length: shards }, (_, shard) => shardPath(table, shard)),
  ).sort()
  const listed = manifest.files.map((file) => file.path).sort()
  if (shards === 0 || expected.join() !== listed.join()) {
    failures.push('the manifest does not list every table')
  }

  const reports = await checkShards(
    {
      directory,
      splitSalt: config.splitSalt,
      files: manifest.files,
      onlyGameId: gameId,
    },
    shards,
    workers,
  )
  failures.push(...reports.flatMap((report) => report.failures))
  const gameIds = reports.flatMap((report) => report.gameIds)
  if (new Set(gameIds).size !== gameIds.length) {
    failures.push('a game appears more than once')
  }
  const deals = reports.flatMap((report) => report.deals)
  failures.push(...splitConflicts(deals))

  const sum = (pick: (report: ShardReport) => number) =>
    reports.reduce((total, report) => total + pick(report), 0)
  const tables = Object.fromEntries(
    TABLE_NAMES.map((table) => [
      table,
      {
        rows: sum((report) => report.tables[table].rows),
        rawBytes: sum((report) => report.tables[table].rawBytes),
        compressedBytes: sum((report) => report.tables[table].compressedBytes),
      },
    ]),
  ) as Record<TableName, TableStats>
  const games = sum((report) => report.games)
  const decisionsLoaded = sum((report) => report.decisionsLoaded)
  if (gameId) {
    if (games === 0) failures.push(`${gameId}: not found`)
  } else {
    if (games !== manifest.stats.games) {
      failures.push('game count differs from the manifest')
    }
    if (tables.actor_inputs.rows !== manifest.stats.decisions) {
      failures.push('decision count differs from the manifest')
    }
    // Every game has one event for its start and one for each transition.
    if (tables.public_events.rows !== games + manifest.stats.transitions) {
      failures.push('transition count differs from the manifest')
    }
    if (decisionsLoaded !== tables.actor_inputs.rows) {
      failures.push('not every decision could be loaded')
    }
  }
  const gamesBySplit: Record<string, number> = {}
  for (const { split } of deals) {
    gamesBySplit[split] = (gamesBySplit[split] ?? 0) + 1
  }

  return {
    games,
    verified: sum((report) => report.verified),
    decisionsLoaded,
    tables,
    gamesBySplit,
    distinctDeals: new Set(deals.map((deal) => deal.fingerprint)).size,
    deals,
    failures,
    engineMatches:
      manifest.versions.engineSourceHash === collectVersions().engineSourceHash,
  }
}
