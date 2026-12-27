/** Replays every game in a dataset directory and checks its manifest. */
import { createHash } from 'node:crypto'
import { createReadStream, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { createInterface } from 'node:readline'
import { createGunzip } from 'node:zlib'
import type { PublicManifest } from '../runner/generate.ts'
import { collectVersions } from '../version.ts'
import { verifyReplay } from './replay.ts'
import type { ReplayRow } from './replay.ts'

export interface VerifyReport {
  readonly games: number
  readonly verified: number
  readonly failures: readonly string[]
  /** False when the installed engine differs from the one that generated. */
  readonly engineMatches: boolean
}

export async function* readRows(path: string): AsyncGenerator<string> {
  const gunzip = createGunzip()
  const source = createReadStream(path)
  source.on('error', (error) => gunzip.destroy(error))
  yield* createInterface({ input: source.pipe(gunzip), crlfDelay: Infinity })
}

export async function verifyDataset(
  directory: string,
  onlyGameId?: string,
): Promise<VerifyReport> {
  const manifest = JSON.parse(
    readFileSync(join(directory, 'manifest.json'), 'utf8'),
  ) as PublicManifest
  const failures: string[] = []
  const seen = new Set<string>()
  let games = 0
  let verified = 0

  for (const file of manifest.files) {
    const hash = createHash('sha256')
    let rows = 0
    for await (const line of readRows(join(directory, file.path))) {
      hash.update(`${line}\n`)
      rows += 1
      const row = JSON.parse(line) as ReplayRow
      if (seen.has(row.gameId)) failures.push(`${row.gameId}: duplicate game`)
      seen.add(row.gameId)
      if (onlyGameId && row.gameId !== onlyGameId) continue
      games += 1
      const result = verifyReplay(row)
      if (result.ok) verified += 1
      else failures.push(`${row.gameId}: ${result.failure}`)
    }
    if (rows !== file.rows) failures.push(`${file.path}: row count differs`)
    if (hash.digest('hex') !== file.contentSha256) {
      failures.push(`${file.path}: checksum differs`)
    }
  }
  if (onlyGameId && games === 0) failures.push(`${onlyGameId}: not found`)
  if (!onlyGameId && games !== manifest.stats.games) {
    failures.push('game count differs from the manifest')
  }

  return {
    games,
    verified,
    failures,
    engineMatches:
      manifest.versions.engineSourceHash === collectVersions().engineSourceHash,
  }
}
