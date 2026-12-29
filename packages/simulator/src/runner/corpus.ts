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
  cpSync,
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
import { createHash, randomBytes } from 'node:crypto'
import { dirname, join, resolve } from 'node:path'
import { Worker } from 'node:worker_threads'
import { gunzipSync } from 'node:zlib'
import {
  blockKey,
  checkpointRoot,
  exportKey,
  noteCheckpoint,
  readExportCheckpoint,
  readVerifyCheckpoint,
  resetExportCheckpoint,
  writeExportCheckpoint,
  writeVerifyCheckpoint,
} from './checkpoints.ts'
import { canonicalJson, sha256Hex } from '../record/canonical.ts'
import { splitConflicts, verifyDataset } from '../record/verify.ts'
import type { VerifyReport } from '../record/verify.ts'
import type { DealEntry } from '../record/verify-shard.ts'
import { parseMasterSeed } from '../rng/streams.ts'
import {
  collectVersions,
  compatibleGeneratorSourceHashes,
  compatibleRecordedVersions,
  recordedVersionsCompatible,
  resumeVersionsMatch,
} from '../version.ts'
import type { Versions } from '../record/replay.ts'
import { configHash, resolveConfig } from './config.ts'
import type { ConfigOverrides, GenerationConfig } from './config.ts'
import { generateDataset } from './generate.ts'
import type { PublicManifest } from './generate.ts'
import { opaqueId } from './game.ts'
import { POLICIES, policyNames } from './policies.ts'
import {
  readDatasetSchema,
  writeTrainingViewDirectory,
  type ViewManifest,
} from '../loader/compat.ts'
import { publishDirectory } from './output.ts'
import {
  ELIGIBILITY_CONTRACT,
  loadTrainingSelection,
} from '../loader/training.ts'
import {
  bindProvenanceIntegrity,
  readViewProvenance,
  shardLines,
  validateViewDirectory,
  VIEW_PROVENANCE_SCHEMA,
  type ViewDealProvenance,
  type ViewProvenance,
} from '../loader/views-validate.ts'
import {
  describeConfigIncompatibility,
  incompatibleConfigFields,
  seedWorkflowFailure,
  type SeedWorkflow,
} from './compat-config.ts'
import { gameReader, shardCountOf } from '../loader/read.ts'
import type { GameRow } from '../record/schema.ts'
import {
  insideBundle,
  normalizeManifestPath,
  pathsOverlap,
  resolveManifestPath,
  sameFsPath,
  storedManifestPath,
} from './paths.ts'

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

export type ProgressReporter = (message: string) => void

export interface PublishHooks {
  readonly beforeTemp?: () => void
  readonly afterTempManifest?: () => void
  readonly beforePublish?: () => void
  readonly afterExportWrite?: (temporary: string) => void
  readonly progress?: ProgressReporter
}

export interface MergeOptions {
  readonly seedWorkflow?: SeedWorkflow
  readonly hooks?: PublishHooks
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

interface LockRecord {
  readonly pid: number
  readonly token: string
}

const heldLocks = new Map<string, string>()

function lockPath(outDir: string): string {
  return join(outDir, 'corpus.lock')
}

function destinationLockPath(outDir: string): string {
  return `${resolve(outDir)}.lock`
}

function processAlive(pid: number): boolean {
  try {
    process.kill(pid, 0)
    return true
  } catch {
    return false
  }
}

function writeLock(path: string): string {
  const token = randomBytes(16).toString('hex')
  const fd = openSync(path, 'wx')
  try {
    writeSync(fd, `${JSON.stringify({ pid: process.pid, token })}\n`)
  } finally {
    closeSync(fd)
  }
  return token
}

function readLock(path: string): LockRecord | null {
  if (!existsSync(path)) return null
  const text = readFileSync(path, 'utf8').trim()
  if (!text) return null
  if (/^\d+$/.test(text)) {
    const pid = Number(text)
    return Number.isInteger(pid) && pid > 0 ? { pid, token: '' } : null
  }
  try {
    const parsed = JSON.parse(text) as { pid?: unknown; token?: unknown }
    if (
      Number.isInteger(parsed.pid) &&
      (parsed.pid as number) > 0 &&
      typeof parsed.token === 'string' &&
      parsed.token
    ) {
      return { pid: parsed.pid as number, token: parsed.token }
    }
  } catch {
    return null
  }
  return null
}

function lockHeld(path: string): boolean {
  const record = readLock(path)
  if (record) return processAlive(record.pid)
  if (!existsSync(path)) return false
  return Date.now() - statSync(path).mtimeMs < 5_000
}

function acquireLockFile(path: string): string {
  try {
    const token = writeLock(path)
    heldLocks.set(path, token)
    return token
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
    const token = writeLock(path)
    heldLocks.set(path, token)
    return token
  } finally {
    const recoverRecord = readLock(recover)
    if (recoverRecord?.pid === process.pid) rmSync(recover, { force: true })
  }
}

function acquireLock(outDir: string): void {
  mkdirSync(outDir, { recursive: true })
  acquireLockFile(lockPath(outDir))
}

function acquireDestinationLock(outDir: string): void {
  mkdirSync(dirname(resolve(outDir)), { recursive: true })
  acquireLockFile(destinationLockPath(outDir))
}

function releaseLockFile(path: string): void {
  const token = heldLocks.get(path)
  const record = readLock(path)
  if (token && record && record.pid === process.pid && record.token === token) {
    rmSync(path, { force: true })
  }
  heldLocks.delete(path)
}

function releaseLock(outDir: string): void {
  releaseLockFile(lockPath(outDir))
}

function releaseDestinationLock(outDir: string): void {
  releaseLockFile(destinationLockPath(outDir))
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

function reportProgress(
  progress: ProgressReporter | undefined,
  message: string,
): void {
  progress?.(message)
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

async function countDispositions(
  directory: string,
): Promise<{ playerActions: number; waitActions: number }> {
  let playerActions = 0
  let waitActions = 0
  for (let shard = 0; shard < shardCountOf(directory); shard += 1) {
    const reader = gameReader(directory, 'behavior', shard)
    try {
      for (;;) {
        const gameId = await reader.nextGameId()
        if (!gameId) break
        const rows = await reader.take(gameId)
        playerActions += rows.filter((row) => row.disposition === 'ACT').length
        waitActions += rows.filter((row) => row.disposition === 'WAIT').length
      }
      await reader.expectEnd()
    } finally {
      await reader.close()
    }
  }
  return { playerActions, waitActions }
}

async function countPlayerActions(directory: string): Promise<number> {
  return (await countDispositions(directory)).playerActions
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

function sameGenerationConfig(
  actual: GenerationConfig,
  expected: GenerationConfig,
): boolean {
  return canonicalJson(actual) === canonicalJson(expected)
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
  const expectedConfig = blockConfig(config, block)
  if (restricted.masterSeed !== masterSeed) {
    reject(`${block.name}: master seed differs`)
  }
  if (!sameGenerationConfig(restricted.config, expectedConfig)) {
    reject(`${block.name}: generation configuration differs`)
  }
  const publicManifest = readBlockManifest(directory)
  if (publicManifest.schemaVersion !== 'literature-dataset/2') {
    reject(`${block.name}: dataset schema differs`)
  }
  if (!recordedVersionsCompatible(publicManifest.versions)) {
    reject(
      `${block.name}: generator, engine, memory or ruleset version differs`,
    )
  }
  if (publicManifest.configHash !== configHash(expectedConfig)) {
    reject(`${block.name}: configuration hash differs`)
  }
  if (publicManifest.config.games !== block.games) {
    reject(`${block.name}: public game count differs`)
  }
  if (publicManifest.config.corpus !== expectedConfig.corpus) {
    reject(`${block.name}: public corpus namespace differs`)
  }
  if (publicManifest.config.shards !== expectedConfig.shards) {
    reject(`${block.name}: shard configuration differs`)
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
  return verifiedPlayerActions(directory, publicManifest)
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
  verifiedBlocks.set(finalDir, {
    report,
    identity: blockIdentity(finalDir),
  })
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

interface VerifiedBlock {
  readonly report: VerifyReport
  readonly identity: string
}

const verifiedBlocks = new Map<string, VerifiedBlock>()
const failedBlocks = new Map<string, VerifiedBlock>()

/** Forgets in-memory verification results, as a new process would. */
export function forgetVerifiedBlocks(): void {
  verifiedBlocks.clear()
  failedBlocks.clear()
}

function blockIdentity(directory: string): string {
  const manifestText = readFileSync(join(directory, 'manifest.json'), 'utf8')
  const restricted = existsSync(join(directory, 'restricted/manifest.json'))
    ? readFileSync(join(directory, 'restricted/manifest.json'), 'utf8')
    : ''
  const manifest = JSON.parse(manifestText) as {
    files?: { path: string }[]
  }
  const files = (manifest.files ?? []).map((file) => {
    const path = join(directory, file.path)
    return existsSync(path)
      ? `${file.path}:${createHash('sha256').update(readFileSync(path)).digest('hex')}`
      : `${file.path}:missing`
  })
  return sha256Hex([manifestText, restricted, ...files].join('\n'))
}

function cachedBlock(directory: string, identity: string): VerifyReport | null {
  const cached = verifiedBlocks.get(directory)
  if (
    cached &&
    cached.identity === identity &&
    cached.report.failures.length === 0
  ) {
    return cached.report
  }
  const key = blockKey(directory)
  const stored = key ? readVerifyCheckpoint(key) : null
  if (!stored) return null
  verifiedBlocks.set(directory, { report: stored, identity })
  noteCheckpoint('reused')
  return stored
}

async function verifyBlockOnce(
  directory: string,
  workers: number,
): Promise<VerifyReport> {
  const identity = blockIdentity(directory)
  const cached = cachedBlock(directory, identity)
  if (cached) return cached
  const failed = failedBlocks.get(directory)
  if (failed && failed.identity === identity) {
    failedBlocks.delete(directory)
    return failed.report
  }
  const key = blockKey(directory)
  const report = await verifyDataset(directory, { workers })
  if (report.failures.length === 0) {
    if (key && blockKey(directory) === key) {
      writeVerifyCheckpoint(key, report)
      noteCheckpoint('verified')
    }
    verifiedBlocks.set(directory, { report, identity })
  } else {
    verifiedBlocks.delete(directory)
  }
  return report
}

function describeProgress(
  label: string,
  done: number,
  total: number,
  started: number,
  processed: number,
): string {
  const elapsed = (performance.now() - started) / 1000
  const rate = elapsed > 0 ? processed / elapsed : 0
  const remaining = total - done
  const eta = rate > 0 ? Math.round(remaining / rate) : null
  return `${label} ${done}/${total} (${Math.round((done / total) * 100)}%) elapsed=${Math.round(elapsed)}s rate=${(rate * 60).toFixed(2)}/min eta=${eta === null ? 'unknown' : `${eta}s`}`
}

async function runPool<T>(
  items: readonly T[],
  concurrency: number,
  task: (item: T) => Promise<void>,
): Promise<void> {
  let next = 0
  let failed = false
  const lanes = Array.from(
    { length: Math.max(1, Math.min(concurrency, items.length)) },
    async () => {
      while (!failed && next < items.length) {
        const item = items[next]
        next += 1
        try {
          await task(item)
        } catch (error) {
          failed = true
          throw error
        }
      }
    },
  )
  const results = await Promise.allSettled(lanes)
  for (const result of results) {
    if (result.status === 'rejected') throw result.reason
  }
}

/** Replays independent blocks side by side before the ordered checks. */
async function preverifyBlocks(
  directories: readonly string[],
  workers: number,
  progress?: ProgressReporter,
): Promise<void> {
  if (!checkpointRoot()) return
  const present = directories.filter((directory) =>
    existsSync(join(directory, 'manifest.json')),
  )
  const pending = present.filter(
    (directory) => !cachedBlock(directory, blockIdentity(directory)),
  )
  reportProgress(
    progress,
    `verify checkpoints reused=${present.length - pending.length} pending=${pending.length}`,
  )
  if (pending.length === 0) return
  const concurrency = Math.max(1, Math.min(workers, pending.length))
  const perBlock = Math.max(2, Math.floor(workers / concurrency))
  const started = performance.now()
  let done = present.length - pending.length
  let processed = 0
  await runPool(pending, concurrency, async (directory) => {
    const identity = blockIdentity(directory)
    const report = await verifyBlockOnce(directory, perBlock)
    if (report.failures.length > 0) {
      failedBlocks.set(directory, { report, identity })
    }
    done += 1
    processed += 1
    reportProgress(
      progress,
      describeProgress(
        'verified blocks',
        done,
        present.length,
        started,
        processed,
      ),
    )
  })
}

function corpusBlockDirectories(directory: string): string[] {
  try {
    const manifest = readCorpusManifest(directory)
    return manifest.blocks.map((block) => join(directory, 'blocks', block.name))
  } catch {
    return []
  }
}

async function collectCorpusDeals(
  outDir: string,
  blocks: CorpusManifest['blocks'],
  workers = 1,
): Promise<DealEntry[]> {
  const deals: DealEntry[] = []
  for (const block of blocks) {
    const report = await verifyBlockOnce(
      join(outDir, 'blocks', block.name),
      workers,
    )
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

function storedSourcePath(
  outDir: string,
  source: string,
  bundleRoot: string,
): string {
  return storedManifestPath(outDir, source, bundleRoot)
}

function resolveSourcePath(
  outDir: string,
  stored: string,
  bundleRoot = outDir,
): string {
  return resolveManifestPath(outDir, stored, 'source', bundleRoot)
}

/** Readers accept references only inside the folder that holds the merge. */
function mergeBundleRoot(outDir: string, sources: readonly string[]): string {
  const root = dirname(resolve(outDir))
  for (const source of sources) {
    if (!insideBundle(source, root)) {
      reject(
        `${source} is outside ${root}. Write the merge beside its sources, or in a folder above them`,
      )
    }
  }
  return root
}

function describeVersions(versions: Versions | undefined): string {
  return `generator ${versions?.generatorVersion ?? 'unknown'} (source ${versions?.generatorSourceHash?.slice(0, 12) ?? 'unknown'})`
}

function versionMismatch(versions: Versions | undefined): string | null {
  const installed = collectVersions()
  if (versions && recordedVersionsCompatible(versions)) return null
  return `generator, engine, memory or ruleset version differs: the corpus was written by ${describeVersions(versions)} and this is ${describeVersions(installed)}. Use the commit that generated the corpus. docs/DATA_GENERATOR.md section 10 covers the exception for older corpora`
}

function sourceBundleRoot(
  directory: string,
  references: readonly string[],
): string {
  return references.some((reference) =>
    normalizeManifestPath(reference, 'source').split('/').includes('..'),
  )
    ? dirname(resolve(directory))
    : resolve(directory)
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
    const sources = manifest.sources ?? []
    const bundleRoot = sourceBundleRoot(
      directory,
      sources.map((source) => source.path),
    )
    for (const source of sources) {
      deals.push(
        ...(await corpusDealEntries(
          resolveSourcePath(directory, source.path, bundleRoot),
        )),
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
        config: ProductionConfig
      }
      if (previous.masterSeed !== masterSeed) reject('master seed differs')
      if (previous.configHash !== hash) reject('configuration differs')
      if (canonicalJson(previous.config) !== canonicalJson(config)) {
        reject('configuration differs')
      }
      if (!resumeVersionsMatch(previous.versions)) {
        reject('generator, engine, memory or ruleset version differs')
      }
      if (existsSync(join(outDir, 'manifest.json'))) {
        const report = await verifyCorpus(outDir, workers)
        if (report.failures.length === 0) {
          return JSON.parse(
            readFileSync(join(outDir, 'manifest.json'), 'utf8'),
          ) as CorpusManifest
        }
        // The old manifest stays until the repaired corpus replaces it.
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
        const report = await verifyBlockOnce(finalDir, 1)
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
        // writeBlock replaces the damaged block once a verified one exists.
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
    const isolation = splitConflicts(
      await collectCorpusDeals(outDir, finished, workers),
    )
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

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function expectedBlockName(index: number): string {
  return `block-${String(index).padStart(5, '0')}`
}

export async function verifyCorpus(
  outDir: string,
  workers = 1,
  progress?: ProgressReporter,
): Promise<{
  games: number
  playerActions: number
  waitActions: number
  truncated: number
  deals: DealEntry[]
  failures: string[]
}> {
  if (!existsSync(join(outDir, 'manifest.json'))) {
    return {
      games: 0,
      playerActions: 0,
      waitActions: 0,
      truncated: 0,
      deals: [],
      failures: ['corpus manifest is missing'],
    }
  }
  let raw: unknown
  try {
    raw = JSON.parse(readFileSync(join(outDir, 'manifest.json'), 'utf8'))
  } catch {
    return {
      games: 0,
      playerActions: 0,
      waitActions: 0,
      truncated: 0,
      deals: [],
      failures: ['corpus manifest is unreadable'],
    }
  }
  if (!isRecord(raw) || typeof raw.schemaVersion !== 'string') {
    return {
      games: 0,
      playerActions: 0,
      waitActions: 0,
      truncated: 0,
      deals: [],
      failures: ['corpus schema version is missing'],
    }
  }
  if (raw.schemaVersion === MERGE_SCHEMA) {
    return verifyMergedCorpus(outDir, workers, 'independent', progress)
  }
  const failures: string[] = []
  const manifest = raw as unknown as CorpusManifest
  const mismatch = versionMismatch(manifest.versions)
  if (mismatch) failures.push(mismatch)
  if (raw.schemaVersion !== PRODUCTION_SCHEMA) {
    failures.push(`unknown corpus schema ${String(raw.schemaVersion)}`)
  }
  if (manifest.datasetSchema !== 'literature-dataset/2') {
    failures.push('canonical dataset schema differs')
  }
  if (!Number.isInteger(manifest.blockSize) || manifest.blockSize < 1) {
    failures.push('invalid block size')
  }
  if (!Number.isInteger(manifest.games) || manifest.games < 0) {
    failures.push('malformed game count')
  }
  if (!Number.isInteger(manifest.playerActions) || manifest.playerActions < 0) {
    failures.push('malformed player-action count')
  }
  if (!isRecord(manifest.target)) {
    failures.push('corpus generation target is missing')
    return {
      games: 0,
      playerActions: 0,
      waitActions: 0,
      truncated: 0,
      deals: [],
      failures,
    }
  }
  if (!Array.isArray(manifest.blocks)) {
    failures.push('corpus blocks are missing')
    return {
      games: 0,
      playerActions: 0,
      waitActions: 0,
      truncated: 0,
      deals: [],
      failures,
    }
  }
  if (manifest.games === 0 || manifest.blocks.length === 0) {
    failures.push('completed corpus has no games')
  }
  let games = 0
  let playerActions = 0
  let waitActions = 0
  let truncated = 0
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
        configHash: string
        config: ProductionConfig
        versions: Versions
      })
    : null
  if (corpusRestricted) {
    if (!sameVersions(corpusRestricted.versions, manifest.versions)) {
      failures.push('corpus versions differ from the restricted manifest')
    }
    try {
      if (productionHash(corpusRestricted.config) !== manifest.configHash) {
        failures.push('production configuration hash differs')
      }
      if (corpusRestricted.configHash !== manifest.configHash) {
        failures.push('restricted configuration hash differs')
      }
      if (
        canonicalJson(corpusRestricted.config.target) !==
        canonicalJson(manifest.target)
      ) {
        failures.push('public and restricted generation targets differ')
      }
      if (corpusRestricted.config.blockSize !== manifest.blockSize) {
        failures.push('public and restricted block sizes differ')
      }
    } catch (error) {
      failures.push((error as Error).message)
    }
  }
  const prefixActions: number[] = []
  if (failures.length === 0) {
    await preverifyBlocks(
      manifest.blocks.map((block) => join(outDir, 'blocks', block.name)),
      workers,
      progress,
    )
  }
  for (const [index, block] of manifest.blocks.entries()) {
    reportProgress(
      progress,
      `verify ${block.name} ${index + 1}/${manifest.blocks.length}`,
    )
    if (block.name !== expectedBlockName(index)) {
      failures.push(`${block.name}: invalid block name`)
    }
    if (!Number.isInteger(block.games) || block.games < 1) {
      failures.push(`${block.name}: malformed game count`)
    }
    if (
      corpusRestricted &&
      index < manifest.blocks.length - 1 &&
      block.games !== manifest.blockSize
    ) {
      failures.push(`${block.name}: block size differs`)
    }
    if (
      corpusRestricted?.config.target.kind === 'games' &&
      index === manifest.blocks.length - 1 &&
      block.games > manifest.blockSize
    ) {
      failures.push(`${block.name}: block size differs`)
    }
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
    const report = await verifyBlockOnce(directory, workers)
    failures.push(...report.failures.map((item) => `${block.name}: ${item}`))
    if (!report.engineMatches) {
      failures.push(
        `${block.name}: installed engine differs from the generator`,
      )
    }
    deals.push(...report.deals)
    const digest = sha256Hex(
      readFileSync(join(directory, 'manifest.json'), 'utf8'),
    )
    if (digest !== block.manifestSha256) {
      failures.push(`${block.name}: manifest checksum differs`)
    }
    const blockManifest = readBlockManifest(directory)
    if (blockManifest.schemaVersion !== 'literature-dataset/2') {
      failures.push(`${block.name}: block version differs`)
    }
    truncated += blockManifest.stats.truncated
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
            index,
            firstGame: block.firstGame,
            games: block.games,
            name: block.name,
          },
        )
      } else {
        actions = await verifiedPlayerActions(directory, blockManifest)
      }
    } catch (error) {
      failures.push((error as Error).message)
    }
    const dispositions = await countDispositions(directory)
    if (dispositions.playerActions !== actions) {
      failures.push(`${block.name}: player-action count differs`)
    }
    if (
      blockManifest.stats.dispositions.WAIT !== undefined &&
      dispositions.waitActions !== blockManifest.stats.dispositions.WAIT
    ) {
      failures.push(`${block.name}: WAIT count differs`)
    }
    waitActions += dispositions.waitActions
    if (block.playerActions !== undefined && actions !== block.playerActions) {
      failures.push(`${block.name}: player-action count differs`)
    }
    playerActions += actions
    prefixActions.push(playerActions)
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
  if (manifest.target?.kind === 'games') {
    if (games !== manifest.target.games) {
      failures.push('corpus game count differs from the requested target')
    }
    if (manifest.overshoot !== 0)
      failures.push('game-count overshoot must be 0')
  }
  if (manifest.target?.kind === 'playerActions') {
    if (playerActions < manifest.target.playerActions) {
      failures.push('player-action target was not reached')
    }
    const expectedOvershoot = Math.max(
      0,
      playerActions - manifest.target.playerActions,
    )
    if (manifest.overshoot !== expectedOvershoot) {
      failures.push('player-action overshoot differs')
    }
    if (
      prefixActions.length > 1 &&
      prefixActions[prefixActions.length - 2] >= manifest.target.playerActions
    ) {
      failures.push('unnecessary extra block after target completion')
    }
  }
  failures.push(...splitConflicts(deals))
  return { games, playerActions, waitActions, truncated, deals, failures }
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
    const sources = raw.sources ?? []
    const bundleRoot = sourceBundleRoot(
      outDir,
      sources.map((source) => source.path),
    )
    for (const source of sources) {
      const stats = await corpusStatistics(
        resolveSourcePath(outDir, source.path, bundleRoot),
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

function writeViewProvenance(
  outDir: string,
  provenance: Omit<ViewProvenance, 'integritySha256'>,
): void {
  writeJson(
    join(outDir, 'restricted-provenance.json'),
    bindProvenanceIntegrity(outDir, provenance),
  )
}

function provenanceDeals(
  deals: readonly DealEntry[],
  represented: ReadonlyMap<string, { dealGroupId: string; split: string }>,
): ViewDealProvenance[] {
  const byGame = new Map(deals.map((deal) => [deal.gameId, deal]))
  return [...represented.entries()]
    .sort(([left], [right]) => left.localeCompare(right))
    .map(([gameId, game]) => {
      const deal = byGame.get(gameId)
      if (!deal) reject(`canonical deal provenance is missing for ${gameId}`)
      if (deal.dealGroupId !== game.dealGroupId || deal.split !== game.split) {
        reject(`canonical identity differs for represented game ${gameId}`)
      }
      return {
        gameId: deal.gameId,
        dealGroupId: deal.dealGroupId,
        split: deal.split,
        fingerprint: deal.fingerprint,
        relatedDealKey: deal.relatedDealKey,
      }
    })
}

function destinationIsOccupied(outDir: string): boolean {
  return existsSync(outDir) && readdirSync(outDir).length > 0
}

function assertSafeDestination(
  outDir: string,
  sources: readonly string[],
  kind: string,
): void {
  for (const source of sources) {
    if (sameFsPath(outDir, source) || pathsOverlap(outDir, source)) {
      reject('the output directory cannot be inside a source')
    }
  }
  if (destinationIsOccupied(outDir)) {
    reject(`${kind} output directory is not empty: ${outDir}`)
  }
}

function ownedTemporaryPath(outDir: string): string {
  return `${resolve(outDir)}.tmp-${process.pid}-${randomBytes(8).toString('hex')}`
}

function assertTemporaryIsolated(
  temporary: string,
  sources: readonly string[],
): void {
  for (const source of sources) {
    if (pathsOverlap(temporary, source)) {
      reject('the output directory cannot be inside a source')
    }
  }
}

/** The corpus and, for a merge, its sources. Verification checks the manifest. */
function corpusFolders(corpusDir: string): string[] {
  try {
    const { sources = [] } = JSON.parse(
      readFileSync(join(corpusDir, 'manifest.json'), 'utf8'),
    ) as { sources?: MergeManifest['sources'] }
    return [
      corpusDir,
      ...sources.map((source) => resolve(corpusDir, source.path)),
    ]
  } catch {
    return [corpusDir]
  }
}

function uniqueResolvedSources(sources: readonly string[]): string[] {
  const resolved = sources.map((source) => resolve(source))
  const seen: string[] = []
  for (const source of resolved) {
    if (seen.some((previous) => sameFsPath(previous, source))) {
      reject('the same source was supplied twice')
    }
    seen.push(source)
  }
  return resolved
}

function readRestrictedCorpus(directory: string): {
  masterSeed: string
  config: ProductionConfig
  versions: Versions
} {
  return JSON.parse(
    readFileSync(join(directory, 'restricted-corpus.json'), 'utf8'),
  ) as {
    masterSeed: string
    config: ProductionConfig
    versions: Versions
  }
}

function assertCompatibleSources(
  leftDir: string,
  rightDir: string,
  workflow: SeedWorkflow,
): void {
  const left = readRestrictedCorpus(leftDir)
  const right = readRestrictedCorpus(rightDir)
  const fields = incompatibleConfigFields(left.config, right.config)
  if (fields.length > 0) {
    reject(describeConfigIncompatibility(rightDir, fields))
  }
  const seedFailure = seedWorkflowFailure(
    workflow,
    left.masterSeed === right.masterSeed,
  )
  if (seedFailure) reject(seedFailure)
}

const EXPORT_SPLITS = ['train', 'validation', 'test'] as const

interface ExpectedDecision {
  readonly gameId: string
  readonly dealGroupId: string
  readonly split: string
}

async function collectExpectedDecisions(
  corpusDir: string,
  split: GameRow['split'] | 'all',
): Promise<Map<string, ExpectedDecision>> {
  const expected = new Map<string, ExpectedDecision>()
  const raw = JSON.parse(
    readFileSync(join(corpusDir, 'manifest.json'), 'utf8'),
  ) as {
    schemaVersion?: string
    sources?: MergeManifest['sources']
    blocks?: CorpusManifest['blocks']
  }
  const directories: string[] = []
  if (raw.schemaVersion === MERGE_SCHEMA) {
    const sources = raw.sources ?? []
    const bundleRoot = sourceBundleRoot(
      corpusDir,
      sources.map((source) => source.path),
    )
    for (const source of sources) {
      const sourceDir = resolveSourcePath(corpusDir, source.path, bundleRoot)
      const manifest = readCorpusManifest(sourceDir)
      for (const block of manifest.blocks) {
        directories.push(join(sourceDir, 'blocks', block.name))
      }
    }
  } else {
    for (const block of raw.blocks ?? []) {
      directories.push(join(corpusDir, 'blocks', block.name))
    }
  }
  const splits =
    split === 'all' ? EXPORT_SPLITS : ([split] as readonly GameRow['split'][])
  for (const directory of directories) {
    for (const current of splits) {
      if (current === 'tactical_holdout') continue
      readDatasetSchema(directory)
      for await (const { decisionId, game } of loadTrainingSelection(
        directory,
        { split: current },
      )) {
        if (expected.has(decisionId)) {
          reject(`canonical export selection repeated ${decisionId}`)
        }
        expected.set(decisionId, {
          gameId: game.gameId,
          dealGroupId: game.dealGroupId,
          split: game.split,
        })
      }
    }
  }
  return expected
}

async function collectExportedDecisions(
  directory: string,
): Promise<Map<string, ExpectedDecision>> {
  const exported = new Map<string, ExpectedDecision>()
  const visit = (current: string, bundleRoot?: string) => {
    const manifest = JSON.parse(
      readFileSync(join(current, 'manifest.json'), 'utf8'),
    ) as {
      files?: { path: string }[]
      blocks?: { name?: string; path?: string }[]
      sources?: { name?: string; path?: string }[]
    }
    const nested = manifest.blocks ?? manifest.sources
    const references = (nested ?? []).map((entry) =>
      String(entry.name ?? entry.path ?? ''),
    )
    const allowedRoot = bundleRoot ?? resolve(current)
    if (nested && !manifest.files) {
      const root =
        bundleRoot ?? sourceBundleRoot(current, references.filter(Boolean))
      for (const block of nested) {
        const name = block.name ?? block.path
        visit(resolveManifestPath(current, name, 'block', root), root)
      }
      return
    }
    for (const entry of manifest.files ?? []) {
      const filePath = resolveManifestPath(
        current,
        entry.path,
        'file',
        allowedRoot,
      )
      const bytes = readFileSync(filePath)
      const content = filePath.endsWith('.gz') ? gunzipSync(bytes) : bytes
      for (const [start, end] of shardLines(content)) {
        const record = JSON.parse(content.toString('utf8', start, end)) as {
          decisionId?: string
          gameId?: string
          dealGroupId?: string
          split?: string
        }
        if (!record.decisionId || !record.gameId || !record.dealGroupId) {
          reject('exported record is missing identity fields')
        }
        if (exported.has(record.decisionId)) {
          reject(`duplicate exported decision ${record.decisionId}`)
        }
        exported.set(record.decisionId, {
          gameId: record.gameId,
          dealGroupId: record.dealGroupId,
          split: String(record.split ?? ''),
        })
      }
    }
  }
  visit(directory)
  return exported
}

async function assertExportCompleteness(
  corpusDir: string,
  viewsDir: string,
  split: GameRow['split'] | 'all',
): Promise<void> {
  const expected = await collectExpectedDecisions(corpusDir, split)
  const exported = await collectExportedDecisions(viewsDir)
  if (exported.size !== expected.size) {
    reject(
      `exported record count ${exported.size} differs from the canonical selection ${expected.size}`,
    )
  }
  for (const [decisionId, identity] of expected) {
    const actual = exported.get(decisionId)
    if (!actual) reject(`exported views omitted decision ${decisionId}`)
    if (actual.gameId !== identity.gameId) {
      reject(`exported decision ${decisionId} has the wrong game identity`)
    }
    if (actual.dealGroupId !== identity.dealGroupId) {
      reject(
        `exported decision ${decisionId} has the wrong deal-group identity`,
      )
    }
    if (actual.split !== identity.split) {
      reject(`exported decision ${decisionId} has the wrong split assignment`)
    }
  }
  for (const decisionId of exported.keys()) {
    if (!expected.has(decisionId)) {
      reject(`exported views contain unexpected decision ${decisionId}`)
    }
  }
}

function exportInWorker(
  source: string,
  target: string,
  split: GameRow['split'] | 'all',
): Promise<number> {
  return new Promise((resolveExport, rejectExport) => {
    const worker = new Worker(new URL('./export-worker.ts', import.meta.url), {
      workerData: { source, target, split },
    })
    let views: number | null = null
    worker.on('message', (value: number) => {
      views = value
    })
    worker.on('error', rejectExport)
    worker.on('exit', (code) => {
      if (views !== null && code === 0) resolveExport(views)
      else rejectExport(new Error(`export worker stopped with code ${code}`))
    })
  })
}

async function prepareExportCheckpoints(
  directories: readonly string[],
  split: GameRow['split'] | 'all',
  workers: number,
  progress?: ProgressReporter,
): Promise<void> {
  const pending: { directory: string; key: string }[] = []
  for (const directory of directories) {
    const key = exportKey(directory, split)
    if (!key) reject(`${directory}: cannot checkpoint this block`)
    if (readExportCheckpoint(key)) noteCheckpoint('exportReused')
    else pending.push({ directory, key })
  }
  reportProgress(
    progress,
    `export checkpoints reused=${directories.length - pending.length} pending=${pending.length}`,
  )
  const started = performance.now()
  let done = directories.length - pending.length
  let processed = 0
  await runPool(pending, workers, async ({ directory, key }) => {
    const target = resetExportCheckpoint(key)
    const views = await exportInWorker(directory, target, split)
    if (exportKey(directory, split) !== key) {
      reject(`${directory}: block changed during export`)
    }
    writeExportCheckpoint(key, views)
    noteCheckpoint('exported')
    done += 1
    processed += 1
    reportProgress(
      progress,
      describeProgress(
        'exported blocks',
        done,
        directories.length,
        started,
        processed,
      ),
    )
  })
}

async function exportBlock(
  source: string,
  target: string,
  split: GameRow['split'] | 'all',
): Promise<{ views: number }> {
  if (!checkpointRoot())
    return writeTrainingViewDirectory(source, target, split)
  const key = exportKey(source, split)
  const stored = key ? readExportCheckpoint(key) : null
  if (!stored) reject(`${source}: export checkpoint is missing or damaged`)
  cpSync(stored.directory, target, { recursive: true })
  const manifest = JSON.parse(
    readFileSync(join(target, 'manifest.json'), 'utf8'),
  ) as ViewManifest
  if (manifest.views !== stored.views) {
    reject(`${source}: export checkpoint count differs`)
  }
  return manifest
}

async function representedGamesOf(
  corpusDir: string,
  viewsDir: string,
  split: GameRow['split'] | 'all',
): Promise<ReadonlyMap<string, { dealGroupId: string; split: string }>> {
  if (!checkpointRoot()) {
    const preview = await validateViewDirectory(viewsDir)
    if (preview.failures.length > 0) reject(preview.failures[0])
    return preview.representedGames
  }
  const games = new Map<string, { dealGroupId: string; split: string }>()
  for (const identity of (
    await collectExpectedDecisions(corpusDir, split)
  ).values()) {
    games.set(identity.gameId, identity)
  }
  return games
}

export async function exportCorpusViews(
  corpusDir: string,
  outDir: string,
  split: GameRow['split'] | 'all' = 'all',
  hooks: PublishHooks = {},
  workers = 1,
): Promise<{
  views: number
  blocks: readonly { name: string; views: number }[]
  eligibility: { ownership: number; imitation: number; value: number }
}> {
  if (outDir.toLowerCase().includes('onedrive')) {
    reject('write production output outside OneDrive')
  }
  const folders = corpusFolders(corpusDir)
  assertSafeDestination(outDir, folders, 'view')
  acquireDestinationLock(outDir)
  let temporary: string | null = null
  try {
    assertSafeDestination(outDir, folders, 'view')
    const sourceManifest = JSON.parse(
      readFileSync(join(corpusDir, 'manifest.json'), 'utf8'),
    ) as { versions?: Versions }
    const mismatch = versionMismatch(sourceManifest.versions)
    if (mismatch) reject(mismatch)
    const verified = await verifyCorpus(corpusDir, workers, hooks.progress)
    if (verified.failures.length > 0) reject(verified.failures[0])
    if (checkpointRoot()) {
      const sources = folders.length > 1 ? folders.slice(1) : [corpusDir]
      await prepareExportCheckpoints(
        sources.flatMap(corpusBlockDirectories),
        split,
        workers,
        hooks.progress,
      )
    }
    hooks.beforeTemp?.()
    temporary = ownedTemporaryPath(outDir)
    assertTemporaryIsolated(temporary, folders)
    mkdirSync(temporary, { recursive: true })
    const raw = JSON.parse(
      readFileSync(join(corpusDir, 'manifest.json'), 'utf8'),
    ) as {
      schemaVersion?: string
      sources?: MergeManifest['sources']
      blocks?: CorpusManifest['blocks']
      versions?: Versions
    }
    if (!raw.versions) reject('source corpus versions are missing')
    const blocks: { name: string; views: number }[] = []
    let views = 0
    if (raw.schemaVersion === MERGE_SCHEMA) {
      const sources = raw.sources ?? []
      const bundleRoot = sourceBundleRoot(
        corpusDir,
        sources.map((source) => source.path),
      )
      for (const [index, source] of sources.entries()) {
        const sourceDir = resolveSourcePath(corpusDir, source.path, bundleRoot)
        const digest = sha256Hex(
          readFileSync(join(sourceDir, 'manifest.json'), 'utf8'),
        )
        if (digest !== source.manifestSha256) {
          reject(`${source.path}: source changed after merge`)
        }
        const name = `source-${String(index).padStart(5, '0')}`
        reportProgress(
          hooks.progress,
          `export ${source.path} ${index + 1}/${sources.length}`,
        )
        const exported = await exportCorpusViewsUnlocked(
          sourceDir,
          join(temporary, name),
          split,
          hooks.progress,
        )
        blocks.push({ name, views: exported.views })
        views += exported.views
      }
    } else {
      const manifest = raw as CorpusManifest
      for (const [index, block] of manifest.blocks.entries()) {
        reportProgress(
          hooks.progress,
          `export ${block.name} ${index + 1}/${manifest.blocks.length}`,
        )
        const written = await exportBlock(
          join(corpusDir, 'blocks', block.name),
          join(temporary, block.name),
          split,
        )
        blocks.push({ name: block.name, views: written.views })
        views += written.views
      }
    }
    writeJson(join(temporary, 'manifest.json'), {
      schemaVersion: 'literature-training-view/3',
      datasetSchema: 'literature-dataset/2',
      split,
      views,
      blocks,
    })
    hooks.afterTempManifest?.()
    const represented = await representedGamesOf(corpusDir, temporary, split)
    writeViewProvenance(temporary, {
      schemaVersion: VIEW_PROVENANCE_SCHEMA,
      datasetSchema: 'literature-dataset/2',
      trainingViewSchema: 'literature-training-view/3',
      eligibilityContract: ELIGIBILITY_CONTRACT,
      split,
      views,
      sourceManifestSha256: sha256Hex(
        readFileSync(join(corpusDir, 'manifest.json'), 'utf8'),
      ),
      versions: raw.versions as unknown as Record<string, unknown>,
      deals: provenanceDeals(verified.deals, represented),
    })
    hooks.afterExportWrite?.(temporary)
    reportProgress(hooks.progress, 'validate exported bundle')
    const report = await validateViewDirectory(temporary, {
      requireProvenance: true,
      nestedProvenance: checkpointRoot() !== null,
    })
    if (report.failures.length > 0) reject(report.failures[0])
    if (report.records !== views) reject('exported view count differs')
    reportProgress(hooks.progress, 'check export completeness')
    await assertExportCompleteness(corpusDir, temporary, split)
    if (split === 'all') {
      let splitTotal = 0
      for (const current of EXPORT_SPLITS) {
        splitTotal += (await collectExpectedDecisions(corpusDir, current)).size
      }
      if (splitTotal !== report.records) {
        reject(
          'split-specific counts do not reconcile with the all-split export',
        )
      }
    }
    hooks.beforePublish?.()
    publishDirectory(temporary, outDir)
    temporary = null
    return { views, blocks, eligibility: report.eligibility }
  } catch (error) {
    if (temporary) rmSync(temporary, { recursive: true, force: true })
    throw error
  } finally {
    releaseDestinationLock(outDir)
  }
}

async function exportCorpusViewsUnlocked(
  corpusDir: string,
  outDir: string,
  split: GameRow['split'] | 'all',
  progress?: ProgressReporter,
): Promise<{
  views: number
  blocks: readonly { name: string; views: number }[]
}> {
  mkdirSync(outDir, { recursive: true })
  const verified = await verifyCorpus(corpusDir, 1, progress)
  if (verified.failures.length > 0) reject(verified.failures[0])
  const raw = JSON.parse(
    readFileSync(join(corpusDir, 'manifest.json'), 'utf8'),
  ) as CorpusManifest
  const blocks: { name: string; views: number }[] = []
  let views = 0
  for (const [index, block] of raw.blocks.entries()) {
    reportProgress(
      progress,
      `export ${block.name} ${index + 1}/${raw.blocks.length}`,
    )
    const written = await exportBlock(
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
  const represented = await representedGamesOf(corpusDir, outDir, split)
  writeViewProvenance(outDir, {
    schemaVersion: VIEW_PROVENANCE_SCHEMA,
    datasetSchema: 'literature-dataset/2',
    trainingViewSchema: 'literature-training-view/3',
    eligibilityContract: ELIGIBILITY_CONTRACT,
    split,
    views,
    sourceManifestSha256: sha256Hex(
      readFileSync(join(corpusDir, 'manifest.json'), 'utf8'),
    ),
    versions: raw.versions as unknown as Record<string, unknown>,
    deals: provenanceDeals(verified.deals, represented),
  })
  if (!checkpointRoot()) {
    const report = await validateViewDirectory(outDir, {
      requireProvenance: true,
    })
    if (report.failures.length > 0) reject(report.failures[0])
    await assertExportCompleteness(corpusDir, outDir, split)
  }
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
  workflow: SeedWorkflow = 'independent',
  progress?: ProgressReporter,
): Promise<{
  games: number
  playerActions: number
  waitActions: number
  truncated: number
  deals: DealEntry[]
  failures: string[]
}> {
  const manifest = JSON.parse(
    readFileSync(join(outDir, 'manifest.json'), 'utf8'),
  ) as MergeManifest
  const failures: string[] = []
  if (manifest.schemaVersion !== MERGE_SCHEMA) {
    failures.push('merged schema differs')
  }
  if (manifest.datasetSchema !== 'literature-dataset/2') {
    failures.push('merged dataset schema differs')
  }
  if (!Array.isArray(manifest.sources) || manifest.sources.length < 2) {
    failures.push('a merge needs at least two sources')
    return {
      games: 0,
      playerActions: 0,
      waitActions: 0,
      truncated: 0,
      deals: [],
      failures,
    }
  }
  const deals: DealEntry[] = []
  const gamesSeen = new Set<string>()
  const decisionsSeen = new Set<string>()
  const paths = new Set<string>()
  const normalized = new Set<string>()
  let games = 0
  let playerActions = 0
  let waitActions = 0
  let truncated = 0
  let versions: Versions | null = null
  const mismatch = versionMismatch(manifest.versions)
  if (mismatch) failures.push(mismatch)
  const bundleRoot = sourceBundleRoot(
    outDir,
    manifest.sources.map((source) => source.path),
  )
  if (checkpointRoot() && failures.length === 0) {
    const directories: string[] = []
    for (const source of manifest.sources) {
      try {
        directories.push(
          ...corpusBlockDirectories(
            resolveSourcePath(outDir, source.path, bundleRoot),
          ),
        )
      } catch {
        // Reported by the ordered checks below.
      }
    }
    await preverifyBlocks(directories, workers, progress)
  }
  for (const source of manifest.sources) {
    let directory: string
    try {
      const identity = normalizeManifestPath(source.path, 'source')
      if (normalized.has(identity)) {
        failures.push(`duplicate source ${identity}`)
        continue
      }
      normalized.add(identity)
      directory = resolveSourcePath(outDir, source.path, bundleRoot)
    } catch (error) {
      failures.push((error as Error).message)
      continue
    }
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
    const sourceManifest = readCorpusManifest(directory)
    const sourceMismatch = versionMismatch(sourceManifest.versions)
    if (sourceMismatch) {
      failures.push(`${source.path}: ${sourceMismatch}`)
    }
    if (versions === null) versions = sourceManifest.versions
    else if (!compatibleRecordedVersions(versions, sourceManifest.versions)) {
      failures.push(
        `${source.path}: generator, engine, memory or ruleset differs`,
      )
    }
    if (
      !compatibleRecordedVersions(sourceManifest.versions, manifest.versions)
    ) {
      failures.push(`${source.path}: merged versions differ`)
    }
    try {
      if (manifest.sources[0]) {
        const first = resolveSourcePath(
          outDir,
          manifest.sources[0].path,
          bundleRoot,
        )
        if (!sameFsPath(first, directory)) {
          assertCompatibleSources(first, directory, workflow)
        }
      }
    } catch (error) {
      failures.push((error as Error).message)
    }
    const report = await verifyCorpus(directory, workers, progress)
    failures.push(...report.failures.map((item) => `${source.path}: ${item}`))
    if (report.games !== source.games) {
      failures.push(`${source.path}: source game count differs`)
    }
    if (report.playerActions !== source.playerActions) {
      failures.push(`${source.path}: source player-action count differs`)
    }
    games += report.games
    playerActions += report.playerActions
    waitActions += report.waitActions
    truncated += report.truncated
    for (const deal of report.deals) {
      if (gamesSeen.has(deal.gameId)) {
        failures.push(`duplicate game ${deal.gameId}`)
      }
      gamesSeen.add(deal.gameId)
    }
    deals.push(...report.deals)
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
  return { games, playerActions, waitActions, truncated, deals, failures }
}

export async function mergeCorpora(
  sources: readonly string[],
  outDir: string,
  workers = 1,
  options: MergeOptions = {},
): Promise<MergeManifest> {
  if (sources.length < 2) reject('a merge needs at least two sources')
  if (outDir.toLowerCase().includes('onedrive')) {
    reject('write production output outside OneDrive')
  }
  const workflow = options.seedWorkflow ?? 'shared'
  const hooks = options.hooks ?? {}
  const resolved = uniqueResolvedSources(sources)
  assertSafeDestination(outDir, resolved, 'merge')
  mergeBundleRoot(outDir, resolved)
  acquireDestinationLock(outDir)
  let temporary: string | null = null
  try {
    assertSafeDestination(outDir, resolved, 'merge')
    const deals: DealEntry[] = []
    const gamesSeen = new Set<string>()
    const decisionsSeen = new Set<string>()
    const entries: MergeSource[] = []
    const namespaces = new Set<string>()
    let versions: Versions | null = null
    let games = 0
    let playerActions = 0
    let baseline: string | null = null
    for (const directory of resolved) {
      if (!existsSync(join(directory, 'manifest.json'))) {
        reject(`${directory}: source corpus manifest is missing`)
      }
      const manifest = readCorpusManifest(directory)
      const mismatch = versionMismatch(manifest.versions)
      if (mismatch) reject(mismatch)
      if (manifest.schemaVersion !== PRODUCTION_SCHEMA) {
        reject(`${directory}: source is not literature-production/1`)
      }
      if (manifest.datasetSchema !== 'literature-dataset/2') {
        reject(`${directory}: source is not literature-dataset/2`)
      }
      if (versions === null) versions = manifest.versions
      else if (!compatibleRecordedVersions(versions, manifest.versions)) {
        reject('generator, engine, ruleset, memory or schema versions differ')
      }
      const restricted = readRestrictedCorpus(directory)
      if (!sameVersions(restricted.versions, manifest.versions)) {
        reject(
          `${directory}: corpus versions differ from the restricted manifest`,
        )
      }
      if (namespaces.has(restricted.config.generation.corpus)) {
        reject('duplicate corpus namespace')
      }
      namespaces.add(restricted.config.generation.corpus)
      if (baseline === null) baseline = directory
      else assertCompatibleSources(baseline, directory, workflow)
    }
    await preverifyBlocks(
      resolved.flatMap(corpusBlockDirectories),
      workers,
      hooks.progress,
    )
    for (const directory of resolved) {
      const report = await verifyCorpus(directory, workers, hooks.progress)
      if (report.failures.length > 0) reject(report.failures[0])
      const manifest = readCorpusManifest(directory)
      for (const deal of report.deals) {
        if (gamesSeen.has(deal.gameId)) reject(`duplicate game ${deal.gameId}`)
        gamesSeen.add(deal.gameId)
      }
      deals.push(...report.deals)
      for (const decisionId of await collectCorpusDecisionIds(
        directory,
        manifest,
      )) {
        if (decisionsSeen.has(decisionId)) {
          reject(`duplicate decision ${decisionId}`)
        }
        decisionsSeen.add(decisionId)
      }
      games += report.games
      playerActions += report.playerActions
    }
    const conflicts = productionDealConflicts(deals)
    if (conflicts.length > 0) reject(conflicts[0])
    if (versions === null) reject('merge has no sources')
    hooks.beforeTemp?.()
    temporary = ownedTemporaryPath(outDir)
    assertTemporaryIsolated(temporary, resolved)
    const bundleRoot = mergeBundleRoot(temporary, resolved)
    for (const directory of resolved) {
      const report = await verifyCorpus(directory, workers, hooks.progress)
      const restricted = readRestrictedCorpus(directory)
      entries.push({
        path: storedSourcePath(temporary, directory, bundleRoot),
        corpus: restricted.config.generation.corpus,
        games: report.games,
        playerActions: report.playerActions,
        manifestSha256: sha256Hex(
          readFileSync(join(directory, 'manifest.json'), 'utf8'),
        ),
      })
    }
    mkdirSync(temporary, { recursive: true })
    const merged: MergeManifest = {
      schemaVersion: MERGE_SCHEMA,
      datasetSchema: 'literature-dataset/2',
      versions,
      games,
      playerActions,
      sources: entries,
    }
    writeJson(join(temporary, 'manifest.json'), merged)
    hooks.afterTempManifest?.()
    const verified = await verifyMergedCorpus(
      temporary,
      workers,
      workflow,
      hooks.progress,
    )
    if (verified.failures.length > 0) reject(verified.failures[0])
    hooks.beforePublish?.()
    publishDirectory(temporary, outDir)
    temporary = null
    return merged
  } catch (error) {
    if (temporary) rmSync(temporary, { recursive: true, force: true })
    throw error
  } finally {
    releaseDestinationLock(outDir)
  }
}

function sourceViewVersions(directory: string): Record<string, unknown> {
  const provenance = readViewProvenance(directory)
  if (!provenance || typeof provenance.versions !== 'object') {
    reject(`${directory}: trusted view provenance is missing`)
  }
  return provenance.versions
}

function assertCompatibleViewVersions(
  left: Record<string, unknown>,
  right: Record<string, unknown>,
  source: string,
): void {
  const fields = [
    ['generatorVersion', 'incompatible generator versions'],
    ['engineSourceHash', 'incompatible engine versions'],
    ['memoryVersion', 'incompatible memory versions'],
    ['beliefProvider', 'incompatible memory versions'],
    ['streamVersion', 'incompatible generator versions'],
    ['rulesetId', 'incompatible engine versions'],
    ['rulesetVersion', 'incompatible engine versions'],
  ] as const
  for (const [field, message] of fields) {
    if (left[field] !== right[field]) reject(`${source}: ${message}`)
  }
  const leftHash = left.generatorSourceHash
  const rightHash = right.generatorSourceHash
  if (
    typeof leftHash !== 'string' ||
    typeof rightHash !== 'string' ||
    !compatibleGeneratorSourceHashes(leftHash, rightHash)
  ) {
    reject(`${source}: incompatible generator versions`)
  }
}

export async function mergeViews(
  sources: readonly string[],
  outDir: string,
  hooks: PublishHooks = {},
): Promise<{
  schemaVersion: 'literature-training-view/3'
  views: number
  sources: readonly { name: string; views: number }[]
}> {
  if (sources.length < 2) reject('a merge needs at least two sources')
  const resolved = uniqueResolvedSources(sources)
  assertSafeDestination(outDir, resolved, 'merge')
  mergeBundleRoot(outDir, resolved)
  acquireDestinationLock(outDir)
  let temporary: string | null = null
  try {
    assertSafeDestination(outDir, resolved, 'merge')
    const entries: { name: string; views: number }[] = []
    const games = new Set<string>()
    const deals: DealEntry[] = []
    const represented = new Map<
      string,
      { dealGroupId: string; split: string }
    >()
    let views = 0
    let versions: Record<string, unknown> | null = null
    for (const [index, directory] of resolved.entries()) {
      reportProgress(
        hooks.progress,
        `merge-views ${index + 1}/${resolved.length}`,
      )
      const sourceVersions = sourceViewVersions(directory)
      if (versions === null) versions = sourceVersions
      else assertCompatibleViewVersions(versions, sourceVersions, directory)
      const report = await validateViewDirectory(directory, {
        requireProvenance: true,
      })
      if (report.failures.length > 0) reject(report.failures[0])
      const manifest = JSON.parse(
        readFileSync(join(directory, 'manifest.json'), 'utf8'),
      ) as {
        schemaVersion?: string
        datasetSchema?: string
        views?: number
      }
      if (manifest.schemaVersion !== 'literature-training-view/3') {
        reject(`${directory}: source is not literature-training-view/3`)
      }
      if (manifest.datasetSchema !== 'literature-dataset/2') {
        reject(`${directory}: source is not literature-dataset/2`)
      }
      if (
        !Number.isInteger(manifest.views) ||
        manifest.views !== report.records
      ) {
        reject(`${directory}: source view count differs`)
      }
      if (report.provenanceDeals.length === 0 && report.records > 0) {
        reject(`${directory}: restricted view provenance is missing`)
      }
      for (const deal of report.provenanceDeals) {
        if (games.has(deal.gameId)) reject(`duplicate game ${deal.gameId}`)
        games.add(deal.gameId)
        deals.push({
          gameId: deal.gameId,
          dealGroupId: deal.dealGroupId,
          split: deal.split,
          fingerprint: deal.fingerprint,
          relatedDealKey: deal.relatedDealKey,
        })
        represented.set(deal.gameId, {
          dealGroupId: deal.dealGroupId,
          split: deal.split,
        })
      }
      views += report.records
    }
    const conflicts = productionDealConflicts(deals)
    if (conflicts.length > 0) reject(conflicts[0])
    if (versions === null) reject('trusted view provenance is missing')
    hooks.beforeTemp?.()
    temporary = ownedTemporaryPath(outDir)
    assertTemporaryIsolated(temporary, resolved)
    const bundleRoot = mergeBundleRoot(temporary, resolved)
    for (const directory of resolved) {
      const report = await validateViewDirectory(directory, {
        requireProvenance: true,
      })
      entries.push({
        name: storedSourcePath(temporary, directory, bundleRoot),
        views: report.records,
      })
    }
    mkdirSync(temporary, { recursive: true })
    const merged = {
      schemaVersion: 'literature-training-view/3' as const,
      datasetSchema: 'literature-dataset/2' as const,
      views,
      sources: entries,
    }
    writeJson(join(temporary, 'manifest.json'), merged)
    hooks.afterTempManifest?.()
    writeViewProvenance(temporary, {
      schemaVersion: VIEW_PROVENANCE_SCHEMA,
      datasetSchema: 'literature-dataset/2',
      trainingViewSchema: 'literature-training-view/3',
      eligibilityContract: ELIGIBILITY_CONTRACT,
      split: 'all',
      views,
      sourceManifestSha256: sha256Hex(canonicalJson(entries)),
      versions,
      deals: provenanceDeals(deals, represented),
    })
    const verified = await validateViewDirectory(temporary, {
      requireProvenance: true,
      bundleRoot: mergeBundleRoot(temporary, resolved),
    })
    if (verified.failures.length > 0) reject(verified.failures[0])
    if (verified.records !== views) reject('merged view count differs')
    hooks.beforePublish?.()
    publishDirectory(temporary, outDir)
    temporary = null
    return { schemaVersion: merged.schemaVersion, views, sources: entries }
  } catch (error) {
    if (temporary) rmSync(temporary, { recursive: true, force: true })
    throw error
  } finally {
    releaseDestinationLock(outDir)
  }
}
