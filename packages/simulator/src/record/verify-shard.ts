/** Checks one shard of every table. */
import { createHash } from 'node:crypto'
import { existsSync, statSync } from 'node:fs'
import { join } from 'node:path'
import { canonicalCardIds } from '@literature/game-engine'
import { loadActorInputs, readRows, shardPath } from '../loader/read.ts'
import { toText } from '../runner/serialize.ts'
import { verifyReplay } from './replay.ts'
import type { ReplayRow } from './replay.ts'
import { TABLE_NAMES, TABLES } from './schema.ts'
import type { SeatEventRow, TableName } from './schema.ts'
import { dealFingerprint, relatedDealKey } from './split.ts'
import { deriveTables } from './tables.ts'
import type { FileEntry } from './writer.ts'

export interface ShardRequest {
  readonly directory: string
  readonly shard: number
  readonly splitSalt: string
  readonly files: readonly FileEntry[]
  /** Checks one replay instead of the files. */
  readonly onlyGameId?: string
}

export interface TableStats {
  readonly rows: number
  readonly rawBytes: number
  readonly compressedBytes: number
}

export interface DealEntry {
  readonly gameId: string
  readonly dealGroupId: string
  readonly fingerprint: string
  readonly relatedDealKey: string
  readonly split: string
}

export interface ShardReport {
  readonly gameIds: readonly string[]
  readonly games: number
  readonly verified: number
  readonly decisionsLoaded: number
  readonly tables: Readonly<Record<TableName, TableStats>>
  readonly deals: readonly DealEntry[]
  readonly failures: readonly string[]
}

const CARDS = canonicalCardIds()

function initialOwners(seatEvents: readonly SeatEventRow[]): number[] {
  const owners = Array<number>(54).fill(-1)
  let seat = 0
  for (const { event } of seatEvents) {
    if (event.kind !== 'initial_hand') continue
    for (const card of event.cards) owners[CARDS.indexOf(card)] = seat
    seat += 1
  }
  return owners
}

export async function verifyShard(request: ShardRequest): Promise<ShardReport> {
  const { directory, shard, splitSalt, files, onlyGameId } = request
  const failures: string[] = []
  const gameIds: string[] = []
  const deals: DealEntry[] = []
  let games = 0
  let verified = 0
  let decisionsLoaded = 0
  const rebuilt = new Map(
    TABLE_NAMES.map((table) => [table, createHash('sha256')]),
  )

  try {
    const replays = readRows(join(directory, shardPath('replays', shard)))
    for await (const line of replays) {
      const row = JSON.parse(line) as ReplayRow
      rebuilt.get('replays')?.update(toText([row]).text)
      gameIds.push(row.gameId)
      if (onlyGameId && row.gameId !== onlyGameId) continue
      games += 1
      const result = verifyReplay(row)
      if (!result.ok) {
        failures.push(`${row.gameId}: ${result.failure}`)
        continue
      }
      try {
        const derived = deriveTables(row, splitSalt)
        for (const table of TABLE_NAMES) {
          if (table === 'replays') continue
          rebuilt.get(table)?.update(toText(derived[table]).text)
        }
        const { split, dealGroupId } = derived.games[0]
        const owners = initialOwners(derived.seat_events)
        deals.push({
          gameId: row.gameId,
          dealGroupId,
          split,
          fingerprint: dealFingerprint(owners),
          relatedDealKey: relatedDealKey(owners),
        })
        verified += 1
      } catch (error) {
        failures.push(`${row.gameId}: ${(error as Error).message}`)
      }
    }
  } catch (error) {
    failures.push((error as Error).message)
  }

  const tables = {} as Record<TableName, TableStats>
  for (const table of TABLE_NAMES) {
    tables[table] = { rows: 0, rawBytes: 0, compressedBytes: 0 }
    if (onlyGameId) continue
    const path = shardPath(table, shard)
    const file = join(directory, path)
    if (!existsSync(file)) {
      failures.push(`${path}: missing`)
      continue
    }
    const stored = createHash('sha256')
    let rows = 0
    let rawBytes = 0
    let problem: string | null = null
    try {
      for await (const line of readRows(file)) {
        stored.update(`${line}\n`)
        rows += 1
        rawBytes += Buffer.byteLength(line) + 1
        // The loader below checks the actor tables.
        if (problem || TABLES[table].folder.startsWith('actor/')) continue
        try {
          TABLES[table].check(JSON.parse(line), table)
        } catch (error) {
          problem = `schema: ${(error as Error).message}`
        }
      }
    } catch (error) {
      problem = (error as Error).message
    }
    if (problem) failures.push(`${path}: ${problem}`)
    tables[table] = { rows, rawBytes, compressedBytes: statSync(file).size }
    const entry = files.find((item) => item.path === path)
    const digest = stored.digest('hex')
    if (rows !== entry?.rows) failures.push(`${path}: row count differs`)
    if (digest !== entry?.contentSha256) {
      failures.push(`${path}: checksum differs`)
    }
    if (digest !== rebuilt.get(table)?.digest('hex')) {
      failures.push(`${path}: does not match its replays`)
    }
  }

  if (!onlyGameId) {
    try {
      for await (const { decisions } of loadActorInputs(directory, shard)) {
        decisionsLoaded += decisions.length
      }
    } catch (error) {
      failures.push(`loader: ${(error as Error).message}`)
    }
  }
  return { gameIds, games, verified, decisionsLoaded, tables, deals, failures }
}
