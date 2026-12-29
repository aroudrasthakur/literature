/**
 * Production corpora are sequences of independent literature-dataset/2 blocks.
 * Each block covers a fixed game-index range, is verified, then renamed into
 * place. Resume keeps finished blocks and regenerates only missing ones.
 *
 * Player-action mode generates complete blocks in index order and stops after
 * the first block that brings the ACT count to the target. The last block is
 * kept whole, so the corpus may overshoot. WAIT rows are not counted.
 */
import {
  closeSync,
  existsSync,
  mkdirSync,
  openSync,
  readdirSync,
  readFileSync,
  renameSync,
  rmSync,
  statfsSync,
  statSync,
  writeFileSync,
  writeSync,
} from 'node:fs'
import { join, relative, resolve } from 'node:path'
import { canonicalJson, sha256Hex } from '../record/canonical.ts'
import { splitConflicts, verifyDataset } from '../record/verify.ts'
import type { DealEntry } from '../record/verify-shard.ts'
import { parseMasterSeed } from '../rng/streams.ts'
import { collectVersions } from '../version.ts'
import type { Versions } from '../record/replay.ts'
import { configHash, resolveConfig } from './config.ts'
import type { ConfigOverrides, GenerationConfig } from './config.ts'
import { generateDataset } from './generate.ts'
import type { PublicManifest } from './generate.ts'
import { opaqueId } from './game.ts'
import { POLICIES, policyNames } from './policies.ts'
import {
  writeTrainingViewDirectory,
  type ViewManifest,
} from '../loader/compat.ts'
import { gameReader, shardCountOf } from '../loader/read.ts'
import type { GameRow } from '../record/schema.ts'

export const PRODUCTION_SCHEMA = 'literature-production/1'
export const MERGE_SCHEMA = 'literature-corpus-merge/1'
export const DEFAULT_BLOCK_SIZE = 250
export const MAX_TARGET_GAMES = 10_000_000

export type GenerationTarget =
  | { readonly kind: 'games'; readonly games: number }
  | {
      readonly kind: 'playerActions'
      readonly playerActions: number
    }

export interface ProductionConfig {
  readonly schemaVersion: typeof PRODUCTION_SCHEMA
  readonly blockSize: number
  readonly target: GenerationTarget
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
  readonly target: GenerationTarget
  readonly games: number
  readonly playerActions: number
  readonly overshoot: number
  readonly blocks: readonly {
    readonly name: string
    readonly firstGame: number
    readonly games: number
    readonly playerActions: number
    readonly manifestSha256: string
  }[]
}

export interface MergeSource {
  readonly path: string
  readonly corpus: string
  readonly games: number
  readonly playerActions: number
  readonly manifestSha256: string
}

export interface MergeManifest {
  readonly schemaVersion: typeof MERGE_SCHEMA
  readonly datasetSchema: 'literature-dataset/2'
  readonly versions: Versions
  readonly games: number
  readonly playerActions: number
  readonly sources: readonly MergeSource[]
}

export interface CorpusHooks {
  readonly afterCanonicalWrite?: (block: BlockPlan) => void
  readonly afterBlockWrite?: (block: BlockPlan) => void
  readonly afterVerify?: (block: BlockPlan) => void
  readonly beforeRename?: (block: BlockPlan) => void
  readonly afterRename?: (block: BlockPlan) => void
  readonly freeBytes?: (path: string) => number
}

function reject(detail: string): never {
  throw new Error(`corpus: ${detail}`)
}

function positiveInteger(name: string, value: unknown, max: number): number {
  if (
    !Number.isInteger(value) ||
    (value as number) < 1 ||
    (value as number) > max
  ) {
    reject(`${name} must be an integer from 1 to ${max}`)
  }
  return value as number
}

export function resolveProductionConfig(
  overrides: ConfigOverrides & {
    readonly blockSize?: number
    readonly schemaVersion?: string
    readonly playerActions?: number
    readonly games?: number
  } = {},
): ProductionConfig {
  const {
    blockSize = DEFAULT_BLOCK_SIZE,
    schemaVersion,
    playerActions,
    games,
    ...generation
  } = overrides
  if (schemaVersion !== undefined && schemaVersion !== PRODUCTION_SCHEMA) {
    reject(`unsupported production schema ${schemaVersion}`)
  }
  if (!Number.isInteger(blockSize) || blockSize < 1 || blockSize > 10_000) {
    reject('blockSize must be an integer from 1 to 10000')
  }
  if (playerActions !== undefined && games !== undefined) {
    reject('specify either games or playerActions, not both')
  }
  const target: GenerationTarget =
    playerActions !== undefined
      ? {
          kind: 'playerActions',
          playerActions: positiveInteger(
            'playerActions',
            playerActions,
            1_000_000_000,
          ),
        }
      : {
          kind: 'games',
          games: positiveInteger('games', games ?? 100, MAX_TARGET_GAMES),
        }
  return {
    schemaVersion: PRODUCTION_SCHEMA,
    blockSize,
    target,
    generation: resolveConfig({
      ...generation,
      games: target.kind === 'games' ? target.games : blockSize,
    }),
  }
}

export function planBlocks(config: ProductionConfig): BlockPlan[] {
  if (config.target.kind !== 'games') {
    reject('player-action mode plans blocks as they finish')
  }
  const blocks: BlockPlan[] = []
  for (
    let firstGame = 0, index = 0;
    firstGame < config.target.games;
    firstGame += config.blockSize, index += 1
  ) {
    const games = Math.min(config.blockSize, config.target.games - firstGame)
    blocks.push({
      index,
      firstGame,
      games,
      name: `block-${String(index).padStart(5, '0')}`,
    })
  }
  return blocks
}

function blockPlan(index: number, firstGame: number, games: number): BlockPlan {
  return {
    index,
    firstGame,
    games,
    name: `block-${String(index).padStart(5, '0')}`,
  }
}

function productionHash(config: ProductionConfig): string {
  return sha256Hex(
    canonicalJson({
      schemaVersion: config.schemaVersion,
      blockSize: config.blockSize,
      target: config.target,
      generation: configHash({
        ...config.generation,
        games:
          config.target.kind === 'games'
            ? config.target.games
            : config.generation.games,
      }),
    }),
  )
}

function writeJson(path: string, value: unknown): void {
  const temporary = `${path}.tmp`
  writeFileSync(temporary, `${JSON.stringify(value, null, 2)}\n`)
  rmSync(path, { force: true })
  renameSync(temporary, path)
}

function lockPath(outDir: string): string {
  return join(outDir, 'corpus.lock')
}

function processAlive(pid: number): boolean {
  try {
    process.kill(pid, 0)
    return true
  } catch {
    return false
  }
}

function writeLock(path: string): void {
  const fd = openSync(path, 'wx')
  try {
    writeSync(fd, `${process.pid}\n`)
  } finally {
    closeSync(fd)
  }
}

function lockPid(path: string): number | null {
  if (!existsSync(path)) return null
  const pid = Number(readFileSync(path, 'utf8').trim())
  return Number.isInteger(pid) && pid > 0 ? pid : null
}

function lockHeld(path: string): boolean {
  const pid = lockPid(path)
  if (pid !== null) return processAlive(pid)
  if (!existsSync(path)) return false
  return Date.now() - statSync(path).mtimeMs < 5_000
}

function acquireLock(outDir: string): void {
  mkdirSync(outDir, { recursive: true })
  const path = lockPath(outDir)
  try {
    writeLock(path)
    return
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'EEXIST') throw error
  }
  if (lockHeld(path)) reject(`another command holds ${path}`)
  const recover = `${path}.recover`
  try {
    writeLock(recover)
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'EEXIST') {
      reject(`another command is recovering ${path}`)
    }
    throw error
  }
  try {
    if (lockHeld(path)) reject(`another command holds ${path}`)
    rmSync(path, { force: true })
    writeLock(path)
  } finally {
    rmSync(recover, { force: true })
  }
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

function playerActionsOf(manifest: PublicManifest): number {
  return manifest.stats.dispositions.ACT ?? 0
}

async function countPlayerActions(directory: string): Promise<number> {
  let actions = 0
  for (let shard = 0; shard < shardCountOf(directory); shard += 1) {
    const reader = gameReader(directory, 'behavior', shard)
    try {
      for (;;) {
        const gameId = await reader.nextGameId()
        if (!gameId) break
        const rows = await reader.take(gameId)
        actions += rows.filter((row) => row.disposition === 'ACT').length
      }
      await reader.expectEnd()
    } finally {
      await reader.close()
    }
  }
  return actions
}

async function blockGameIds(directory: string): Promise<string[]> {
  const ids: string[] = []
  for (let shard = 0; shard < shardCountOf(directory); shard += 1) {
    const reader = gameReader(directory, 'games', shard)
    try {
      for (;;) {
        const gameId = await reader.nextGameId()
        if (!gameId) break
        ids.push(gameId)
        await reader.take(gameId)
      }
      await reader.expectEnd()
    } finally {
      await reader.close()
    }
  }
  return ids
}

async function verifiedPlayerActions(
  directory: string,
  manifest: PublicManifest,
): Promise<number> {
  const counted = await countPlayerActions(directory)
  if (counted !== playerActionsOf(manifest)) {
    reject(`${directory}: ACT count differs from the behavior table`)
  }
  return counted
}

async function verifyBlockIdentity(
  directory: string,
  masterSeed: string,
  config: ProductionConfig,
  block: BlockPlan,
): Promise<number> {
  const restricted = JSON.parse(
    readFileSync(join(directory, 'restricted/manifest.json'), 'utf8'),
  ) as {
    masterSeed: string
    config: GenerationConfig
  }
  if (restricted.masterSeed !== masterSeed) {
    reject(`${block.name}: master seed differs`)
  }
  if (restricted.config.corpus !== config.generation.corpus) {
    reject(`${block.name}: corpus namespace differs`)
  }
  if (restricted.config.games !== block.games) {
    reject(`${block.name}: game count differs`)
  }
  const expected = Array.from({ length: block.games }, (_, index) =>
    opaqueId(
      masterSeed,
      config.generation.corpus,
      'game',
      block.firstGame + index,
    ),
  )
  const actual = (await blockGameIds(directory)).sort()
  if (
    actual.length !== expected.length ||
    actual.some((gameId, index) => gameId !== [...expected].sort()[index])
  ) {
    reject(`${block.name}: game-index range differs`)
  }
  return verifiedPlayerActions(directory, readBlockManifest(directory))
}

async function writeBlock(
  outDir: string,
  masterSeed: string,
  config: ProductionConfig,
  block: BlockPlan,
  workers: number,
  hooks: CorpusHooks = {},
): Promise<PublicManifest> {
  const available = (hooks.freeBytes ?? freeBytes)(outDir)
  if (available < 64 * 1024 * 1024) {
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
  hooks.afterCanonicalWrite?.(block)
  hooks.afterBlockWrite?.(block)
  const report = await verifyDataset(temporary, { workers: 1 })
  if (report.failures.length > 0) {
    reject(`${block.name} failed verification: ${report.failures[0]}`)
  }
  hooks.afterVerify?.(block)
  hooks.beforeRename?.(block)
  rmSync(finalDir, { recursive: true, force: true })
  renameSync(temporary, finalDir)
  hooks.afterRename?.(block)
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

function readBlockManifest(directory: string): PublicManifest {
  return JSON.parse(
    readFileSync(join(directory, 'manifest.json'), 'utf8'),
  ) as PublicManifest
}

async function collectCorpusDeals(
  outDir: string,
  blocks: CorpusManifest['blocks'],
): Promise<DealEntry[]> {
  const deals: DealEntry[] = []
  for (const block of blocks) {
    const report = await verifyDataset(join(outDir, 'blocks', block.name), {
      workers: 1,
    })
    if (report.failures.length > 0) {
      reject(`${block.name}: ${report.failures[0]}`)
    }
    deals.push(...report.deals)
  }
  return deals
}

async function collectDecisionIds(directory: string): Promise<string[]> {
  const ids: string[] = []
  for (let shard = 0; shard < shardCountOf(directory); shard += 1) {
    const reader = gameReader(directory, 'behavior', shard)
    try {
      for (;;) {
        const gameId = await reader.nextGameId()
        if (!gameId) break
        const rows = await reader.take(gameId)
        for (const row of rows) {
          if (row.decisionId) ids.push(row.decisionId)
        }
      }
      await reader.expectEnd()
    } finally {
      await reader.close()
    }
  }
  return ids
}

function readCorpusManifest(directory: string): CorpusManifest {
  return JSON.parse(
    readFileSync(join(directory, 'manifest.json'), 'utf8'),
  ) as CorpusManifest
}

function storedSourcePath(outDir: string, source: string): string {
  const resolved = resolve(source)
  const stored = relative(resolve(outDir), resolved)
  return stored && !stored.startsWith('..') ? stored : resolved
}

function resolveSourcePath(outDir: string, stored: string): string {
  return resolve(outDir, stored)
}

export function productionDealConflicts(games: readonly DealEntry[]): string[] {
  const failures = splitConflicts(games)
  for (const key of ['fingerprint', 'relatedDealKey'] as const) {
    const seen = new Map<string, string>()
    for (const game of games) {
      const value = game[key]
      if (!value) continue
      const previous = seen.get(value)
      if (previous !== undefined && previous !== game.dealGroupId) {
        failures.push(`equivalent production deal ${key}`)
      }
      seen.set(value, game.dealGroupId)
    }
  }
  return failures
}

async function corpusDealEntries(directory: string): Promise<DealEntry[]> {
  const manifest = JSON.parse(
    readFileSync(join(directory, 'manifest.json'), 'utf8'),
  ) as {
    schemaVersion?: string
    blocks: CorpusManifest['blocks']
    sources?: MergeManifest['sources']
  }
  if (manifest.schemaVersion === MERGE_SCHEMA) {
    const deals: DealEntry[] = []
    for (const source of manifest.sources ?? []) {
      deals.push(
        ...(await corpusDealEntries(resolveSourcePath(directory, source.path))),
      )
    }
    return deals
  }
  return collectCorpusDeals(directory, manifest.blocks)
}

export async function isolateCorpora(
  directories: readonly string[],
): Promise<string[]> {
  const deals: DealEntry[] = []
  for (const directory of directories) {
    if (existsSync(join(directory, 'manifest.json'))) {
      const schema = (
        JSON.parse(readFileSync(join(directory, 'manifest.json'), 'utf8')) as {
          schemaVersion?: string
        }
      ).schemaVersion
      if (
        schema === PRODUCTION_SCHEMA ||
        schema === MERGE_SCHEMA ||
        existsSync(join(directory, 'blocks'))
      ) {
        const report = await verifyCorpus(directory)
        if (report.failures.length > 0) {
          return report.failures.map((item) => `${directory}: ${item}`)
        }
        deals.push(...(await corpusDealEntries(directory)))
        continue
      }
    }
    const report = await verifyDataset(directory, { workers: 1 })
    if (report.failures.length > 0) {
      return report.failures.map((item) => `${directory}: ${item}`)
    }
    deals.push(...report.deals)
  }
  return productionDealConflicts(deals)
}

function finishedEntry(
  block: BlockPlan,
  directory: string,
  playerActions: number,
): CorpusManifest['blocks'][number] {
  return {
    name: block.name,
    firstGame: block.firstGame,
    games: block.games,
    playerActions,
    manifestSha256: sha256Hex(
      readFileSync(join(directory, 'manifest.json'), 'utf8'),
    ),
  }
}

export async function runCorpus(options: {
  readonly masterSeed: string
  readonly config: ProductionConfig
  readonly outDir: string
  readonly workers: number
  readonly resume?: boolean
  readonly hooks?: CorpusHooks
}): Promise<CorpusManifest> {
  const masterSeed = parseMasterSeed(options.masterSeed)
  const { config, outDir, workers } = options
  const hooks = options.hooks ?? {}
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
      if (existsSync(join(outDir, 'manifest.json'))) {
        const report = await verifyCorpus(outDir, workers)
        if (report.failures.length === 0) {
          return JSON.parse(
            readFileSync(join(outDir, 'manifest.json'), 'utf8'),
          ) as CorpusManifest
        }
        rmSync(join(outDir, 'manifest.json'), { force: true })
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

    const finished: CorpusManifest['blocks'][number][] = []
    let playerActions = 0
    let games = 0

    const takeBlock = async (block: BlockPlan) => {
      const finalDir = join(outDir, 'blocks', block.name)
      const manifestPath = join(finalDir, 'manifest.json')
      if (options.resume && existsSync(manifestPath)) {
        const report = await verifyDataset(finalDir, { workers: 1 })
        if (report.failures.length === 0 && report.games === block.games) {
          const actions = await verifyBlockIdentity(
            finalDir,
            masterSeed,
            config,
            block,
          )
          finished.push(finishedEntry(block, finalDir, actions))
          playerActions += actions
          games += block.games
          return
        }
        rmSync(finalDir, { recursive: true, force: true })
      }
      await writeBlock(outDir, masterSeed, config, block, workers, hooks)
      const actions = await verifyBlockIdentity(
        finalDir,
        masterSeed,
        config,
        block,
      )
      finished.push(finishedEntry(block, finalDir, actions))
      playerActions += actions
      games += block.games
    }

    if (config.target.kind === 'games') {
      for (const block of planBlocks(config)) await takeBlock(block)
    } else {
      let index = 0
      let firstGame = 0
      while (playerActions < config.target.playerActions) {
        if (firstGame >= MAX_TARGET_GAMES) {
          reject('player-action target was not reached within the game limit')
        }
        await takeBlock(blockPlan(index, firstGame, config.blockSize))
        index += 1
        firstGame += config.blockSize
      }
    }

    const names = readdirSync(join(outDir, 'blocks')).filter(
      (name) => !name.endsWith('.tmp'),
    )
    if (names.length !== finished.length) {
      reject('block count does not match the plan')
    }
    const planned = new Set(finished.map((block) => block.name))
    for (const name of names) {
      if (!planned.has(name)) reject(`unexpected block ${name}`)
    }
    const isolation = splitConflicts(await collectCorpusDeals(outDir, finished))
    if (isolation.length > 0) reject(isolation[0])
    const targetCount =
      config.target.kind === 'playerActions'
        ? config.target.playerActions
        : playerActions
    const manifest: CorpusManifest = {
      schemaVersion: PRODUCTION_SCHEMA,
      datasetSchema: 'literature-dataset/2',
      versions,
      configHash: hash,
      blockSize: config.blockSize,
      target: config.target,
      games,
      playerActions,
      overshoot:
        config.target.kind === 'playerActions'
          ? Math.max(0, playerActions - targetCount)
          : 0,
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
): Promise<{
  games: number
  playerActions: number
  failures: string[]
}> {
  const raw = JSON.parse(
    readFileSync(join(outDir, 'manifest.json'), 'utf8'),
  ) as { schemaVersion?: string }
  if (raw.schemaVersion === MERGE_SCHEMA) {
    return verifyMergedCorpus(outDir, workers)
  }
  const manifest = raw as CorpusManifest
  const failures: string[] = []
  let games = 0
  let playerActions = 0
  const seen = new Set<string>()
  const deals: DealEntry[] = []
  let expectedFirst = 0
  const ranges: { first: number; last: number; name: string }[] = []
  const restrictedPath = join(outDir, 'restricted-corpus.json')
  if (!existsSync(restrictedPath)) {
    failures.push('restricted corpus manifest is missing')
  }
  const corpusRestricted = existsSync(restrictedPath)
    ? (JSON.parse(readFileSync(restrictedPath, 'utf8')) as {
        masterSeed: string
        config: ProductionConfig
        versions: Versions
      })
    : null
  if (
    corpusRestricted &&
    !sameVersions(corpusRestricted.versions, manifest.versions)
  ) {
    failures.push('corpus versions differ from the restricted manifest')
  }
  for (const block of manifest.blocks) {
    if (block.firstGame !== expectedFirst) {
      failures.push(
        `${block.name}: game range starts at ${block.firstGame}, expected ${expectedFirst}`,
      )
    }
    expectedFirst += block.games
    ranges.push({
      first: block.firstGame,
      last: block.firstGame + block.games - 1,
      name: block.name,
    })
    const directory = join(outDir, 'blocks', block.name)
    if (!existsSync(directory)) {
      failures.push(`${block.name}: missing block`)
      continue
    }
    const report = await verifyDataset(directory, { workers })
    failures.push(...report.failures.map((item) => `${block.name}: ${item}`))
    deals.push(...report.deals)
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
    let actions = 0
    try {
      if (corpusRestricted) {
        actions = await verifyBlockIdentity(
          directory,
          corpusRestricted.masterSeed,
          corpusRestricted.config,
          {
            index: 0,
            firstGame: block.firstGame,
            games: block.games,
            name: block.name,
          },
        )
      } else {
        actions = await verifiedPlayerActions(
          directory,
          readBlockManifest(directory),
        )
      }
    } catch (error) {
      failures.push((error as Error).message)
    }
    if (block.playerActions !== undefined && actions !== block.playerActions) {
      failures.push(`${block.name}: player-action count differs`)
    }
    playerActions += actions
    games += report.games
    if (seen.has(block.name)) failures.push(`${block.name}: duplicate block`)
    seen.add(block.name)
  }
  for (let i = 0; i < ranges.length; i += 1) {
    for (let j = i + 1; j < ranges.length; j += 1) {
      if (
        ranges[i].first <= ranges[j].last &&
        ranges[j].first <= ranges[i].last
      ) {
        failures.push(`${ranges[i].name} overlaps ${ranges[j].name}`)
      }
    }
  }
  const present = existsSync(join(outDir, 'blocks'))
    ? readdirSync(join(outDir, 'blocks')).filter(
        (name) => !name.endsWith('.tmp'),
      )
    : []
  for (const name of present) {
    if (!seen.has(name)) failures.push(`unexpected block ${name}`)
  }
  if (games !== manifest.games) failures.push('corpus game count differs')
  if (
    manifest.playerActions !== undefined &&
    playerActions !== manifest.playerActions
  ) {
    failures.push('corpus player-action count differs')
  }
  if (
    manifest.target?.kind === 'playerActions' &&
    playerActions < manifest.target.playerActions
  ) {
    failures.push('player-action target was not reached')
  }
  failures.push(...splitConflicts(deals))
  return { games, playerActions, failures }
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

export async function corpusStatistics(outDir: string): Promise<{
  readonly games: number
  readonly playerActions: number
  readonly finished: number
  readonly truncated: number
  readonly decisions: number
  readonly blocks: number
}> {
  const raw = JSON.parse(
    readFileSync(join(outDir, 'manifest.json'), 'utf8'),
  ) as {
    schemaVersion?: string
    sources?: MergeManifest['sources']
  }
  if (raw.schemaVersion === MERGE_SCHEMA) {
    let games = 0
    let playerActions = 0
    let finished = 0
    let truncated = 0
    let decisions = 0
    let blocks = 0
    for (const source of raw.sources ?? []) {
      const stats = await corpusStatistics(
        resolveSourcePath(outDir, source.path),
      )
      games += stats.games
      playerActions += stats.playerActions
      finished += stats.finished
      truncated += stats.truncated
      decisions += stats.decisions
      blocks += stats.blocks
    }
    return { games, playerActions, finished, truncated, decisions, blocks }
  }
  const manifest = raw as CorpusManifest
  let finished = 0
  let truncated = 0
  let decisions = 0
  let playerActions = 0
  for (const block of manifest.blocks) {
    const stats = readBlockManifest(join(outDir, 'blocks', block.name)).stats
    finished += stats.finished
    truncated += stats.truncated
    decisions += stats.decisions
    playerActions += await countPlayerActions(
      join(outDir, 'blocks', block.name),
    )
  }
  return {
    games: manifest.games,
    playerActions,
    finished,
    truncated,
    decisions,
    blocks: manifest.blocks.length,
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
  const raw = JSON.parse(
    readFileSync(join(corpusDir, 'manifest.json'), 'utf8'),
  ) as {
    schemaVersion?: string
    sources?: MergeManifest['sources']
    blocks?: CorpusManifest['blocks']
  }
  if (existsSync(outDir) && readdirSync(outDir).length > 0) {
    reject(`view output directory is not empty: ${outDir}`)
  }
  mkdirSync(outDir, { recursive: true })
  const blocks: { name: string; views: number }[] = []
  let views = 0
  if (raw.schemaVersion === MERGE_SCHEMA) {
    for (const [index, source] of (raw.sources ?? []).entries()) {
      const name = `source-${String(index).padStart(5, '0')}`
      const exported = await exportCorpusViews(
        resolve(corpusDir, source.path),
        join(outDir, name),
        split,
      )
      blocks.push({ name, views: exported.views })
      views += exported.views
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
  const manifest = raw as CorpusManifest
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

async function collectCorpusDecisionIds(
  directory: string,
  manifest: CorpusManifest,
): Promise<string[]> {
  const ids: string[] = []
  for (const block of manifest.blocks) {
    ids.push(
      ...(await collectDecisionIds(join(directory, 'blocks', block.name))),
    )
  }
  return ids
}

async function verifyMergedCorpus(
  outDir: string,
  workers: number,
): Promise<{
  games: number
  playerActions: number
  failures: string[]
}> {
  const manifest = JSON.parse(
    readFileSync(join(outDir, 'manifest.json'), 'utf8'),
  ) as MergeManifest
  const failures: string[] = []
  if (manifest.datasetSchema !== 'literature-dataset/2') {
    failures.push('merged dataset schema differs')
  }
  if (!Array.isArray(manifest.sources) || manifest.sources.length < 2) {
    failures.push('a merge needs at least two sources')
    return { games: 0, playerActions: 0, failures }
  }
  const deals: DealEntry[] = []
  const gamesSeen = new Set<string>()
  const decisionsSeen = new Set<string>()
  const paths = new Set<string>()
  let games = 0
  let playerActions = 0
  let versions: Versions | null = null
  for (const source of manifest.sources) {
    const directory = resolveSourcePath(outDir, source.path)
    if (paths.has(directory)) {
      failures.push(`duplicate source ${source.path}`)
      continue
    }
    paths.add(directory)
    if (!existsSync(join(directory, 'manifest.json'))) {
      failures.push(`${source.path}: missing source corpus`)
      continue
    }
    const digest = sha256Hex(
      readFileSync(join(directory, 'manifest.json'), 'utf8'),
    )
    if (digest !== source.manifestSha256) {
      failures.push(`${source.path}: source manifest checksum differs`)
    }
    const report = await verifyCorpus(directory, workers)
    failures.push(...report.failures.map((item) => `${source.path}: ${item}`))
    if (report.games !== source.games) {
      failures.push(`${source.path}: source game count differs`)
    }
    if (report.playerActions !== source.playerActions) {
      failures.push(`${source.path}: source player-action count differs`)
    }
    const sourceManifest = readCorpusManifest(directory)
    if (versions === null) versions = sourceManifest.versions
    else if (!sameVersions(versions, sourceManifest.versions)) {
      failures.push(
        `${source.path}: generator, engine, memory or ruleset differs`,
      )
    }
    if (!sameVersions(sourceManifest.versions, manifest.versions)) {
      failures.push(`${source.path}: merged versions differ`)
    }
    games += report.games
    playerActions += report.playerActions
    const sourceDeals = await corpusDealEntries(directory)
    for (const deal of sourceDeals) {
      if (gamesSeen.has(deal.gameId)) {
        failures.push(`duplicate game ${deal.gameId}`)
      }
      gamesSeen.add(deal.gameId)
    }
    deals.push(...sourceDeals)
    for (const decisionId of await collectCorpusDecisionIds(
      directory,
      sourceManifest,
    )) {
      if (decisionsSeen.has(decisionId)) {
        failures.push(`duplicate decision ${decisionId}`)
      }
      decisionsSeen.add(decisionId)
    }
  }
  failures.push(...productionDealConflicts(deals))
  if (games !== manifest.games) failures.push('merged game count differs')
  if (playerActions !== manifest.playerActions) {
    failures.push('merged player-action count differs')
  }
  return { games, playerActions, failures }
}

export async function mergeCorpora(
  sources: readonly string[],
  outDir: string,
  workers = 1,
): Promise<MergeManifest> {
  if (sources.length < 2) reject('a merge needs at least two sources')
  if (outDir.toLowerCase().includes('onedrive')) {
    reject('write production output outside OneDrive')
  }
  if (existsSync(outDir) && readdirSync(outDir).length > 0) {
    reject(`merge output directory is not empty: ${outDir}`)
  }
  const resolved = sources.map((source) => resolve(source))
  if (new Set(resolved).size !== resolved.length) {
    reject('the same corpus was supplied twice')
  }
  const deals: DealEntry[] = []
  const gamesSeen = new Set<string>()
  const decisionsSeen = new Set<string>()
  const entries: MergeSource[] = []
  let versions: Versions | null = null
  let games = 0
  let playerActions = 0
  for (const directory of resolved) {
    if (
      resolve(outDir) === directory ||
      resolve(outDir).startsWith(`${directory}\\`) ||
      resolve(outDir).startsWith(`${directory}/`)
    ) {
      reject('merge output cannot be inside a source corpus')
    }
    const report = await verifyCorpus(directory, workers)
    if (report.failures.length > 0) reject(report.failures[0])
    const manifest = readCorpusManifest(directory)
    if (manifest.schemaVersion !== PRODUCTION_SCHEMA) {
      reject(`${directory}: source is not literature-production/1`)
    }
    if (manifest.datasetSchema !== 'literature-dataset/2') {
      reject(`${directory}: source is not literature-dataset/2`)
    }
    if (versions === null) versions = manifest.versions
    else if (!sameVersions(versions, manifest.versions)) {
      reject('generator, engine, ruleset, memory or schema versions differ')
    }
    const restricted = JSON.parse(
      readFileSync(join(directory, 'restricted-corpus.json'), 'utf8'),
    ) as { config: ProductionConfig }
    const sourceDeals = await corpusDealEntries(directory)
    for (const deal of sourceDeals) {
      if (gamesSeen.has(deal.gameId)) reject(`duplicate game ${deal.gameId}`)
      gamesSeen.add(deal.gameId)
    }
    deals.push(...sourceDeals)
    for (const decisionId of await collectCorpusDecisionIds(
      directory,
      manifest,
    )) {
      if (decisionsSeen.has(decisionId)) {
        reject(`duplicate decision ${decisionId}`)
      }
      decisionsSeen.add(decisionId)
    }
    entries.push({
      path: storedSourcePath(outDir, directory),
      corpus: restricted.config.generation.corpus,
      games: report.games,
      playerActions: report.playerActions,
      manifestSha256: sha256Hex(
        readFileSync(join(directory, 'manifest.json'), 'utf8'),
      ),
    })
    games += report.games
    playerActions += report.playerActions
  }
  const conflicts = productionDealConflicts(deals)
  if (conflicts.length > 0) reject(conflicts[0])
  if (versions === null) reject('merge has no sources')
  mkdirSync(outDir, { recursive: true })
  const merged: MergeManifest = {
    schemaVersion: MERGE_SCHEMA,
    datasetSchema: 'literature-dataset/2',
    versions,
    games,
    playerActions,
    sources: entries,
  }
  writeJson(join(outDir, 'manifest.json'), merged)
  const verified = await verifyMergedCorpus(outDir, workers)
  if (verified.failures.length > 0) {
    rmSync(join(outDir, 'manifest.json'), { force: true })
    reject(verified.failures[0])
  }
  return merged
}

export async function mergeViews(
  sources: readonly string[],
  outDir: string,
): Promise<{
  schemaVersion: 'literature-training-view/3'
  views: number
  sources: readonly { name: string; views: number }[]
}> {
  if (sources.length < 2) reject('a merge needs at least two sources')
  if (existsSync(outDir) && readdirSync(outDir).length > 0) {
    reject(`merge output directory is not empty: ${outDir}`)
  }
  const resolved = sources.map((source) => resolve(source))
  if (new Set(resolved).size !== resolved.length) {
    reject('the same view directory was supplied twice')
  }
  const entries: { name: string; views: number }[] = []
  let views = 0
  for (const directory of resolved) {
    const manifestPath = join(directory, 'manifest.json')
    if (!existsSync(manifestPath)) {
      reject(`${directory}: view manifest is missing`)
    }
    const manifest = JSON.parse(readFileSync(manifestPath, 'utf8')) as {
      schemaVersion?: string
      datasetSchema?: string
      views?: number
      files?: { path: string }[]
      blocks?: { name?: string; path?: string }[]
      sources?: { name?: string; path?: string }[]
    }
    if (manifest.schemaVersion !== 'literature-training-view/3') {
      reject(`${directory}: source is not literature-training-view/3`)
    }
    if (
      manifest.datasetSchema !== undefined &&
      manifest.datasetSchema !== 'literature-dataset/2'
    ) {
      reject(`${directory}: source is not literature-dataset/2`)
    }
    if (!Number.isInteger(manifest.views) || (manifest.views ?? 0) < 1) {
      reject(`${directory}: source view count is missing`)
    }
    const nested = manifest.blocks ?? manifest.sources
    if (manifest.files) {
      for (const file of manifest.files) {
        if (!existsSync(join(directory, file.path))) {
          reject(`${directory}: missing view part ${file.path}`)
        }
      }
    } else if (nested) {
      for (const child of nested) {
        const name = child.name ?? child.path
        if (!name || !existsSync(join(directory, name))) {
          reject(`${directory}: missing nested views`)
        }
      }
    } else {
      reject(`${directory}: view manifest lists neither files nor blocks`)
    }
    entries.push({
      name: storedSourcePath(outDir, directory),
      views: manifest.views as number,
    })
    views += manifest.views as number
  }
  mkdirSync(outDir, { recursive: true })
  const merged = {
    schemaVersion: 'literature-training-view/3' as const,
    datasetSchema: 'literature-dataset/2' as const,
    views,
    sources: entries,
  }
  writeJson(join(outDir, 'manifest.json'), merged)
  return { schemaVersion: merged.schemaVersion, views, sources: entries }
}
