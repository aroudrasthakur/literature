/** Streams dataset files. Tables of a shard list games in the same order. */
import { once } from 'node:events'
import { createReadStream, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { createGunzip } from 'node:zlib'
import { SchemaError, TABLES } from '../record/schema.ts'
import type { TableName, TableRow } from '../record/schema.ts'
import { buildActorInput } from './actor.ts'
import type { ActorInput } from './actor.ts'

/** Lines of a gzip file. A damaged file is an error, never a shorter file. */
export async function* readRows(path: string): AsyncGenerator<string> {
  const source = createReadStream(path)
  const gunzip = createGunzip()
  source.on('error', (error) => gunzip.destroy(error))
  source.pipe(gunzip).setEncoding('utf8')
  let rest = ''
  try {
    for await (const chunk of gunzip as AsyncIterable<string>) {
      const lines = (rest + chunk).split('\n')
      rest = lines[lines.length - 1]
      for (let index = 0; index < lines.length - 1; index += 1) {
        yield lines[index]
      }
    }
    if (rest) yield rest
  } finally {
    // Also runs when the caller stops early. The file is closed on return.
    gunzip.destroy()
    source.destroy()
    if (!source.closed) await once(source, 'close')
  }
}

export function shardPath(table: TableName, shard: number): string {
  return `${TABLES[table].folder}/part-${String(shard).padStart(5, '0')}.jsonl.gz`
}

export function shardCountOf(directory: string): number {
  const manifest = JSON.parse(
    readFileSync(join(directory, 'manifest.json'), 'utf8'),
  ) as { files: readonly { path: string }[] }
  const folder = `${TABLES.actor_inputs.folder}/`
  return manifest.files.filter((file) => file.path.startsWith(folder)).length
}

/** Reads a table one game at a time, checking every row. */
export function gameReader<T extends TableName>(
  directory: string,
  table: T,
  shard: number,
) {
  const lines = readRows(join(directory, shardPath(table, shard)))
  let row: TableRow<T> | null = null
  async function advance(): Promise<void> {
    const { value, done } = await lines.next()
    row = done
      ? null
      : (TABLES[table].check(JSON.parse(value), table) as TableRow<T>)
  }
  let ready: Promise<void>
  function start(): void {
    ready = advance()
    // Reported by the next await; this only prevents an unhandled rejection.
    ready.catch(() => {})
  }
  start()
  return {
    async nextGameId(): Promise<string | null> {
      await ready
      return row && row.gameId
    },
    async take(gameId: string): Promise<TableRow<T>[]> {
      await ready
      const rows: TableRow<T>[] = []
      while (row && row.gameId === gameId) {
        rows.push(row)
        start()
        await ready
      }
      return rows
    },
    async expectEnd(): Promise<void> {
      await ready
      if (row) throw new SchemaError(`${table}: rows are out of game order`)
    },
    /** Releases the file when reading stops early. */
    async close(): Promise<void> {
      await ready.catch(() => {})
      await lines.return(undefined)
    },
  }
}

export interface LoadedDecision {
  /** Join key for targets. It is not part of the actor's input. */
  readonly decisionId: string
  readonly input: ActorInput
}

/** Opens only files under `actor/`. */
export async function* loadActorInputs(
  directory: string,
  shard: number,
  wanted?: (gameId: string) => boolean,
): AsyncGenerator<{
  readonly gameId: string
  readonly decisions: readonly LoadedDecision[]
  readonly decisionCount: number
}> {
  const events = gameReader(directory, 'public_events', shard)
  const seatEvents = gameReader(directory, 'seat_events', shard)
  const inputs = gameReader(directory, 'actor_inputs', shard)
  try {
    for (;;) {
      const gameId = await events.nextGameId()
      if (gameId === null) break
      const publicRows = await events.take(gameId)
      const seatRows = await seatEvents.take(gameId)
      const inputRows = await inputs.take(gameId)
      const decisions =
        wanted && !wanted(gameId)
          ? []
          : inputRows.map((row) => ({
              decisionId: row.decisionId,
              input: buildActorInput(row, publicRows, seatRows),
            }))
      yield { gameId, decisions, decisionCount: inputRows.length }
    }
    await seatEvents.expectEnd()
    await inputs.expectEnd()
  } finally {
    await Promise.all([events.close(), seatEvents.close(), inputs.close()])
  }
}
