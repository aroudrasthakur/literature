/**
 * Writes one dataset directory:
 *
 *   manifest.json              shareable; written last
 *   actor/<table>/             public_events, seat_events, actor_inputs
 *   restricted/manifest.json   master seed, split salt and configuration
 *   restricted/<table>/        replays, behavior, labels, games
 */
import { existsSync, mkdirSync, readdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { createShardWriter } from '../record/writer.ts'
import type { FileEntry } from '../record/writer.ts'
import { DATASET_SCHEMA, TABLE_NAMES, TABLES } from '../record/schema.ts'
import type { Versions } from '../record/replay.ts'
import { parseMasterSeed, STREAM_VERSION } from '../rng/streams.ts'
import { collectVersions } from '../version.ts'
import { configHash, publicConfig } from './config.ts'
import type { GenerationConfig, PublicConfig } from './config.ts'
import type { GameSummary } from './game.ts'
import { POLICIES, policyNames } from './policies.ts'
import { playGames } from './pool.ts'

export interface GenerationStats {
  readonly games: number
  readonly finished: number
  readonly truncated: number
  readonly transitions: number
  readonly maxTransitions: number
  /** Times a policy was asked: it acted or chose to wait. */
  readonly decisions: number
  readonly timeouts: number
  /** Turns by disposition, and deadlines by cause and by automatic result. */
  readonly dispositions: Readonly<Record<string, number>>
  readonly expiryCauses: Readonly<Record<string, number>>
  readonly automaticResults: Readonly<Record<string, number>>
  readonly winsByTeam: Readonly<Record<'A' | 'B', number>>
  /** Number of games that reached, expired or produced each of these. */
  readonly gamesByPhase: Readonly<Record<string, number>>
  readonly gamesByExpiry: Readonly<Record<string, number>>
  readonly gamesByEvent: Readonly<Record<string, number>>
}

export interface PublicManifest {
  readonly schemaVersion: string
  readonly versions: Versions
  readonly config: PublicConfig
  readonly configHash: string
  readonly stats: GenerationStats
  readonly files: readonly FileEntry[]
}

function count(totals: Record<string, number>, keys: readonly string[]): void {
  for (const key of keys) totals[key] = (totals[key] ?? 0) + 1
}

function addCounts(
  totals: Record<string, number>,
  counts: Readonly<Record<string, number>>,
): void {
  for (const [key, value] of Object.entries(counts)) {
    totals[key] = (totals[key] ?? 0) + value
  }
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
    dispositions: {} as Record<string, number>,
    expiryCauses: {} as Record<string, number>,
    automaticResults: {} as Record<string, number>,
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
      addCounts(stats.dispositions, summary.dispositions)
      addCounts(stats.expiryCauses, summary.expiryCauses)
      addCounts(stats.automaticResults, summary.automaticResults)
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
  /** Global index of the first game. Later blocks keep the corpus sequence. */
  readonly firstGame?: number
}

function writeJson(path: string, value: unknown): void {
  writeFileSync(path, `${JSON.stringify(value, null, 2)}\n`)
}

export async function generateDataset(
  options: GenerateOptions,
): Promise<PublicManifest> {
  const { config, outDir, workers } = options
  const firstGame = options.firstGame ?? 0
  if (!Number.isInteger(firstGame) || firstGame < 0) {
    throw new Error('firstGame must be a nonnegative integer')
  }
  const masterSeed = parseMasterSeed(options.masterSeed)
  if (existsSync(outDir) && readdirSync(outDir).length > 0) {
    throw new Error(`Output directory is not empty: ${outDir}`)
  }
  const restricted = join(outDir, 'restricted')
  mkdirSync(restricted, { recursive: true })
  writeJson(join(restricted, 'manifest.json'), {
    masterSeed,
    streamVersion: STREAM_VERSION,
    policies: [...new Set(config.rosterMix.flatMap(policyNames))]
      .map((name) => POLICIES[name].id)
      .sort(),
    config,
  })

  const versions = collectVersions()
  const writers = TABLE_NAMES.map((table) => ({
    table,
    writer: createShardWriter(outDir, TABLES[table].folder, config.shards),
  }))
  const { stats, add } = createStats()
  await playGames(
    { masterSeed, config, versions },
    workers,
    async ({ tables, summary }) => {
      for (const { table, writer } of writers) {
        const { text, rows } = tables[table]
        await writer.write(summary.gameId, text, rows)
      }
      add(summary)
    },
    firstGame,
  )
  const shared = publicConfig(config)
  const files = await Promise.all(writers.map(({ writer }) => writer.close()))
  const manifest: PublicManifest = {
    schemaVersion: DATASET_SCHEMA,
    versions,
    config: shared,
    configHash: configHash(config),
    stats,
    files: files.flat(),
  }
  writeJson(join(outDir, 'manifest.json'), manifest)
  return manifest
}
