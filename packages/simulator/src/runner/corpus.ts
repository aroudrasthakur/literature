/**
 * Production corpora are sequences of independent literature-dataset/2 blocks.
 * Each block covers a fixed game-index range, is verified, then renamed into
 * place. Resume keeps finished blocks and regenerates only missing ones.
 */
import {
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  renameSync,
  rmSync,
  statfsSync,
  writeFileSync,
} from 'node:fs'
import { join } from 'node:path'
import { canonicalJson, sha256Hex } from '../record/canonical.ts'
import { verifyDataset } from '../record/verify.ts'
import { parseMasterSeed } from '../rng/streams.ts'
import { collectVersions } from '../version.ts'
import type { Versions } from '../record/replay.ts'
import type { GameRow } from '../record/schema.ts'
import { configHash, resolveConfig } from './config.ts'
import type { ConfigOverrides, GenerationConfig } from './config.ts'
import { generateDataset } from './generate.ts'
import type { PublicManifest } from './generate.ts'
import { POLICIES, policyNames } from './policies.ts'
import {
  writeTrainingViewDirectory,
  type ViewManifest,
} from '../loader/compat.ts'

export const PRODUCTION_SCHEMA = 'literature-production/1'
export const DEFAULT_BLOCK_SIZE = 250

export interface ProductionConfig {
  readonly schemaVersion: typeof PRODUCTION_SCHEMA
  readonly blockSize: number
  readonly generation: GenerationConfig
}

export interface BlockPlan {
  readonly index: number
  readonly firstGame: number
  readonly games: number
  readonly name: string
}

export interface CorpusManifest {
  readonly schemaVersion: typeof PRODUCTION_SCHEMA
  readonly datasetSchema: 'literature-dataset/2'
  readonly versions: Versions
  readonly configHash: string
  readonly blockSize: number
  readonly games: number
  readonly blocks: readonly {
    readonly name: string
    readonly firstGame: number
    readonly games: number
    readonly manifestSha256: string
  }[]
}

function reject(detail: string): never {
  throw new Error(`corpus: ${detail}`)
}

export function resolveProductionConfig(
  overrides: ConfigOverrides & {
    readonly blockSize?: number
    readonly schemaVersion?: string
  } = {},
): ProductionConfig {
  const {
    blockSize = DEFAULT_BLOCK_SIZE,
    schemaVersion,
    ...generation
  } = overrides
  if (schemaVersion !== undefined && schemaVersion !== PRODUCTION_SCHEMA) {
    reject(`unsupported production schema ${schemaVersion}`)
  }
  if (!Number.isInteger(blockSize) || blockSize < 1 || blockSize > 10_000) {
    reject('blockSize must be an integer from 1 to 10000')
  }
  return {
    schemaVersion: PRODUCTION_SCHEMA,
    blockSize,
    generation: resolveConfig(generation),
  }
}

export function planBlocks(config: ProductionConfig): BlockPlan[] {
  const blocks: BlockPlan[] = []
  for (
    let firstGame = 0, index = 0;
    firstGame < config.generation.games;
    firstGame += config.blockSize, index += 1
  ) {
    const games = Math.min(
      config.blockSize,
      config.generation.games - firstGame,
    )
    blocks.push({
      index,
      firstGame,
      games,
      name: `block-${String(index).padStart(5, '0')}`,
    })
  }
  return blocks
}

function productionHash(config: ProductionConfig): string {
  return sha256Hex(
    canonicalJson({
      schemaVersion: config.schemaVersion,
      blockSize: config.blockSize,
      generation: configHash(config.generation),
    }),
  )
}

function writeJson(path: string, value: unknown): void {
  writeFileSync(path, `${JSON.stringify(value, null, 2)}\n`)
}

function lockPath(outDir: string): string {
  return join(outDir, 'corpus.lock')
}

function acquireLock(outDir: string): void {
  mkdirSync(outDir, { recursive: true })
  const path = lockPath(outDir)
  if (existsSync(path)) {
    reject(`another command holds ${path}`)
  }
  writeFileSync(path, `${process.pid}\n`, { flag: 'wx' })
}

function releaseLock(outDir: string): void {
  rmSync(lockPath(outDir), { force: true })
}

function freeBytes(path: string): number {
  const stats = statfsSync(path)
  return Number(stats.bavail) * Number(stats.bsize)
}

function sameVersions(left: Versions, right: Versions): boolean {
  return (
    left.engineSourceHash === right.engineSourceHash &&
    left.generatorSourceHash === right.generatorSourceHash &&
    left.generatorVersion === right.generatorVersion &&
    left.memoryVersion === right.memoryVersion &&
    left.beliefProvider === right.beliefProvider &&
    left.streamVersion === right.streamVersion &&
    left.rulesetId === right.rulesetId &&
    left.rulesetVersion === right.rulesetVersion
  )
}

function blockConfig(
  config: ProductionConfig,
  block: BlockPlan,
): GenerationConfig {
  return resolveConfig({
    ...config.generation,
    games: block.games,
  })
}

async function writeBlock(
  outDir: string,
  masterSeed: string,
  config: ProductionConfig,
  block: BlockPlan,
  workers: number,
): Promise<PublicManifest> {
  if (freeBytes(outDir) < 64 * 1024 * 1024) {
    reject('less than 64 MiB of free disk remains')
  }
  const finalDir = join(outDir, 'blocks', block.name)
  const temporary = `${finalDir}.tmp`
  rmSync(temporary, { recursive: true, force: true })
  const manifest = await generateDataset({
    masterSeed,
    config: blockConfig(config, block),
    outDir: temporary,
    workers,
    firstGame: block.firstGame,
  })
  const report = await verifyDataset(temporary, { workers: 1 })
  if (report.failures.length > 0) {
    reject(`${block.name} failed verification: ${report.failures[0]}`)
  }
  rmSync(finalDir, { recursive: true, force: true })
  renameSync(temporary, finalDir)
  return manifest
}

function readRestricted(directory: string): {
  masterSeed: string
  config: GenerationConfig
} {
  return JSON.parse(
    readFileSync(join(directory, 'restricted/manifest.json'), 'utf8'),
  ) as { masterSeed: string; config: GenerationConfig }
}

export async function runCorpus(options: {
  readonly masterSeed: string
  readonly config: ProductionConfig
  readonly outDir: string
  readonly workers: number
  readonly resume?: boolean
}): Promise<CorpusManifest> {
  const masterSeed = parseMasterSeed(options.masterSeed)
  const { config, outDir, workers } = options
  if (outDir.toLowerCase().includes('onedrive')) {
    reject('write production output outside OneDrive')
  }
  acquireLock(outDir)
  try {
    const versions = collectVersions()
    const hash = productionHash(config)
    const restrictedPath = join(outDir, 'restricted-corpus.json')
    if (options.resume) {
      if (!existsSync(restrictedPath)) reject('nothing to resume')
      const previous = JSON.parse(readFileSync(restrictedPath, 'utf8')) as {
        masterSeed: string
        configHash: string
        versions: Versions
      }
      if (previous.masterSeed !== masterSeed) reject('master seed differs')
      if (previous.configHash !== hash) reject('configuration differs')
      if (!sameVersions(previous.versions, versions)) {
        reject('generator, engine, memory or ruleset version differs')
      }
    } else if (
      existsSync(outDir) &&
      readdirSync(outDir).some((name) => name !== 'corpus.lock')
    ) {
      reject(`output directory is not empty: ${outDir}`)
    }
    mkdirSync(join(outDir, 'blocks'), { recursive: true })
    writeJson(restrictedPath, {
      masterSeed,
      configHash: hash,
      versions,
      config,
      policies: [...new Set(config.generation.rosterMix.flatMap(policyNames))]
        .map((name) => POLICIES[name].id)
        .sort(),
    })

    const blocks = planBlocks(config)
    const finished: CorpusManifest['blocks'][number][] = []
    for (const block of blocks) {
      const finalDir = join(outDir, 'blocks', block.name)
      const manifestPath = join(finalDir, 'manifest.json')
      if (options.resume && existsSync(manifestPath)) {
        const report = await verifyDataset(finalDir, { workers: 1 })
        if (report.failures.length === 0 && report.games === block.games) {
          finished.push({
            name: block.name,
            firstGame: block.firstGame,
            games: block.games,
            manifestSha256: sha256Hex(readFileSync(manifestPath, 'utf8')),
          })
          continue
        }
        rmSync(finalDir, { recursive: true, force: true })
      }
      await writeBlock(outDir, masterSeed, config, block, workers)
      finished.push({
        name: block.name,
        firstGame: block.firstGame,
        games: block.games,
        manifestSha256: sha256Hex(
          readFileSync(join(finalDir, 'manifest.json'), 'utf8'),
        ),
      })
    }

    const names = readdirSync(join(outDir, 'blocks')).filter(
      (name) => !name.endsWith('.tmp'),
    )
    if (names.length !== blocks.length) {
      reject('block count does not match the plan')
    }
    const planned = new Set(blocks.map((block) => block.name))
    for (const name of names) {
      if (!planned.has(name)) reject(`unexpected block ${name}`)
    }
    const manifest: CorpusManifest = {
      schemaVersion: PRODUCTION_SCHEMA,
      datasetSchema: 'literature-dataset/2',
      versions,
      configHash: hash,
      blockSize: config.blockSize,
      games: config.generation.games,
      blocks: finished,
    }
    writeJson(join(outDir, 'manifest.json'), manifest)
    return manifest
  } finally {
    releaseLock(outDir)
  }
}

export async function verifyCorpus(
  outDir: string,
  workers = 1,
): Promise<{ games: number; failures: string[] }> {
  const manifest = JSON.parse(
    readFileSync(join(outDir, 'manifest.json'), 'utf8'),
  ) as CorpusManifest
  const failures: string[] = []
  let games = 0
  const seen = new Set<string>()
  let expectedFirst = 0
  for (const block of manifest.blocks) {
    if (block.firstGame !== expectedFirst) {
      failures.push(
        `${block.name}: game range starts at ${block.firstGame}, expected ${expectedFirst}`,
      )
    }
    expectedFirst += block.games
    const directory = join(outDir, 'blocks', block.name)
    const report = await verifyDataset(directory, { workers })
    failures.push(...report.failures.map((item) => `${block.name}: ${item}`))
    const digest = sha256Hex(
      readFileSync(join(directory, 'manifest.json'), 'utf8'),
    )
    if (digest !== block.manifestSha256) {
      failures.push(`${block.name}: manifest checksum differs`)
    }
    const restricted = readRestricted(directory)
    if (restricted.config.games !== block.games) {
      failures.push(`${block.name}: game count differs`)
    }
    games += report.games
    if (seen.has(block.name)) failures.push(`${block.name}: duplicate block`)
    seen.add(block.name)
  }
  if (games !== manifest.games) failures.push('corpus game count differs')
  return { games, failures }
}

export function corpusStatus(outDir: string): {
  readonly complete: boolean
  readonly blocks: number
  readonly locked: boolean
} {
  const blocksDir = join(outDir, 'blocks')
  const blocks = existsSync(blocksDir)
    ? readdirSync(blocksDir).filter((name) =>
        existsSync(join(blocksDir, name, 'manifest.json')),
      ).length
    : 0
  return {
    complete: existsSync(join(outDir, 'manifest.json')),
    blocks,
    locked: existsSync(lockPath(outDir)),
  }
}

export async function exportCorpusViews(
  corpusDir: string,
  outDir: string,
  split: GameRow['split'] | 'all' = 'all',
): Promise<{
  views: number
  blocks: readonly { name: string; views: number }[]
}> {
  const manifest = JSON.parse(
    readFileSync(join(corpusDir, 'manifest.json'), 'utf8'),
  ) as CorpusManifest
  if (existsSync(outDir) && readdirSync(outDir).length > 0) {
    reject(`view output directory is not empty: ${outDir}`)
  }
  mkdirSync(outDir, { recursive: true })
  const blocks: { name: string; views: number }[] = []
  let views = 0
  for (const block of manifest.blocks) {
    const written: ViewManifest = await writeTrainingViewDirectory(
      join(corpusDir, 'blocks', block.name),
      join(outDir, block.name),
      split,
    )
    blocks.push({ name: block.name, views: written.views })
    views += written.views
  }
  writeJson(join(outDir, 'manifest.json'), {
    schemaVersion: 'literature-training-view/3',
    datasetSchema: 'literature-dataset/2',
    split,
    views,
    blocks,
  })
  return { views, blocks }
}
