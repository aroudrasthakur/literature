/**
 * Gzipped JSONL shards. A row's shard depends only on its game ID, and rows
 * arrive in game order, so the same data always produces the same files.
 */
import { createHash } from 'node:crypto'
import { createWriteStream, mkdirSync } from 'node:fs'
import { once } from 'node:events'
import { join } from 'node:path'
import { pipeline } from 'node:stream/promises'
import { createGzip } from 'node:zlib'
import { sha256Hex } from './canonical.ts'

export interface FileEntry {
  readonly path: string
  readonly rows: number
  /** Hash of the uncompressed text: gzip headers differ between platforms. */
  readonly contentSha256: string
}

export interface ShardWriter {
  /** `text` holds `rows` complete lines. */
  readonly write: (gameId: string, text: string, rows: number) => Promise<void>
  readonly close: () => Promise<FileEntry[]>
}

export function createShardWriter(
  root: string,
  table: string,
  shardCount: number,
): ShardWriter {
  mkdirSync(join(root, table), { recursive: true })
  const shards = Array.from({ length: shardCount }, (_, index) => {
    const path = `${table}/part-${String(index).padStart(5, '0')}.jsonl.gz`
    const gzip = createGzip()
    const done = pipeline(gzip, createWriteStream(join(root, path)))
    // Reported by close(); this only prevents an unhandled rejection first.
    done.catch(() => {})
    return { path, gzip, done, rows: 0, hash: createHash('sha256') }
  })

  return {
    async write(gameId, text, rows) {
      const index = parseInt(sha256Hex(gameId).slice(0, 8), 16) % shardCount
      const shard = shards[index]
      shard.rows += rows
      shard.hash.update(text)
      if (!shard.gzip.write(text)) await once(shard.gzip, 'drain')
    },
    async close() {
      return Promise.all(
        shards.map(async (shard) => {
          shard.gzip.end()
          await shard.done
          return {
            path: shard.path,
            rows: shard.rows,
            contentSha256: shard.hash.digest('hex'),
          }
        }),
      )
    },
  }
}
