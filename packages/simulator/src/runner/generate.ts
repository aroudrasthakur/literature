/**
 * Writes one dataset directory:
 *
 *   manifest.json                      shareable; written last
 *   restricted/manifest.json           master seed and configuration
 *   restricted/replays/part-*.jsonl.gz
 */
import { existsSync, mkdirSync, readdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { createShardWriter } from '../record/writer.ts'
import type { FileEntry } from '../record/writer.ts'
import type { Versions } from '../record/replay.ts'
import { parseMasterSeed, STREAM_VERSION } from '../rng/streams.ts'
import { collectVersions, SCHEMA_VERSION } from '../version.ts'
import { configHash } from './config.ts'
import type { GenerationConfig } from './config.ts'
import type { GameSummary } from './game.ts'
import { playGames } from './pool.ts'

export interface GenerationStats {
  readonly games: number
  readonly finished: number
  readonly truncated: number
  readonly transitions: number
  readonly maxTransitions: number
  readonly decisions: number
  readonly timeouts: number
  readonly winsByTeam: Readonly<Record<'A' | 'B', number>>
  /** Number of games that reached, expired or produced each of these. */
  readonly gamesByPhase: Readonly<Record<string, number>>
  readonly gamesByExpiry: Readonly<Record<string, number>>
  readonly gamesByEvent: Readonly<Record<string, number>>
}

export interface PublicManifest {
  readonly schemaVersion: number
  readonly versions: Versions
  readonly config: GenerationConfig
  readonly configHash: string
  readonly stats: GenerationStats
  readonly files: readonly FileEntry[]
}

function count(totals: Record<string, number>, keys: readonly string[]): void {
  for (const key of keys) totals[key] = (totals[key] ?? 0) + 1
}

export function createStats() {
  const stats = {
    games: 0,
    finished: 0,
    truncated: 0,
    transitions: 0,
    maxTransitions: 0,
    decisions: 0,
    timeouts: 0,
    winsByTeam: { A: 0, B: 0 },
    gamesByPhase: {} as Record<string, number>,
    gamesByExpiry: {} as Record<string, number>,
    gamesByEvent: {} as Record<string, number>,
  }
  return {
    stats,
    add(summary: GameSummary): void {
      stats.games += 1
      stats[summary.termination] += 1
      stats.transitions += summary.transitions
      stats.maxTransitions = Math.max(stats.maxTransitions, summary.transitions)
      stats.decisions += summary.decisions
      stats.timeouts += summary.timeouts
      if (summary.winner) stats.winsByTeam[summary.winner] += 1
      count(stats.gamesByPhase, summary.phases)
      count(stats.gamesByExpiry, summary.expired)
      count(stats.gamesByEvent, summary.events)
    },
  }
}

export interface GenerateOptions {
  /** Restricted: written only to the restricted manifest. */
  readonly masterSeed: string
  readonly config: GenerationConfig
  readonly outDir: string
  readonly workers: number
}

function writeJson(path: string, value: unknown): void {
  writeFileSync(path, `${JSON.stringify(value, null, 2)}\n`)
}

export async function generateDataset(
  options: GenerateOptions,
): Promise<PublicManifest> {
  const { config, outDir, workers } = options
  const masterSeed = parseMasterSeed(options.masterSeed)
  if (existsSync(outDir) && readdirSync(outDir).length > 0) {
    throw new Error(`Output directory is not empty: ${outDir}`)
  }
  const restricted = join(outDir, 'restricted')
  mkdirSync(restricted, { recursive: true })
  writeJson(join(restricted, 'manifest.json'), {
    masterSeed,
    streamVersion: STREAM_VERSION,
    config,
  })

  const versions = collectVersions()
  const writer = createShardWriter(outDir, 'restricted/replays', config.shards)
  const { stats, add } = createStats()
  await playGames(
    { masterSeed, config, versions },
    workers,
    async ({ line, summary }) => {
      await writer.write(summary.gameId, line)
      add(summary)
    },
  )
  const manifest: PublicManifest = {
    schemaVersion: SCHEMA_VERSION,
    versions,
    config,
    configHash: configHash(config),
    stats,
    files: await writer.close(),
  }
  writeJson(join(outDir, 'manifest.json'), manifest)
  return manifest
}
