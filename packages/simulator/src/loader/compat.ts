/**
 * Versioned training view over literature-dataset/2.
 *
 * The seven simulator tables stay canonical. This adapter reconstructs actor
 * inputs and targets without rewriting histories per decision. It refuses to
 * emit Python schema-version 1 records, because that conversion would drop
 * authorized fields. Version 3 adds decision metadata outside the actor input.
 */
import { createHash } from 'node:crypto'
import {
  createWriteStream,
  mkdirSync,
  readFileSync,
  renameSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import { dirname, join } from 'node:path'
import { createGzip } from 'node:zlib'
import { canonicalJson } from '../record/canonical.ts'
import { DATASET_SCHEMA, SchemaError } from '../record/schema.ts'
import type { GameRow } from '../record/schema.ts'
import type { ActorInput } from './actor.ts'
import {
  createWorkingDirectory,
  publishDirectory,
  requireEmptyOutput,
} from '../runner/output.ts'
import { gameReader, shardCountOf } from './read.ts'
import { loadTrainingExamples } from './training.ts'
import type {
  DecisionMetadata,
  Selection,
  Targets,
  TrainingExample,
} from './training.ts'

export const TRAINING_VIEW_SCHEMA = 'literature-training-view/3'
export const PREVIOUS_TRAINING_VIEW_SCHEMA = 'literature-training-view/2'
export const PYTHON_TRAINING_SCHEMA = 1
export const VIEW_PART_ROWS = 10_000

export interface TrainingView {
  readonly schemaVersion: typeof TRAINING_VIEW_SCHEMA
  readonly datasetSchema: typeof DATASET_SCHEMA
  readonly gameId: string
  readonly dealGroupId: string
  readonly split: GameRow['split']
  readonly provenance: GameRow['provenance']
  readonly termination: GameRow['termination']
  readonly truncated: boolean
  readonly decisionId: string
  readonly input: ActorInput
  readonly targets: Targets
  readonly metadata: DecisionMetadata
}

export interface PythonV1CarryReport {
  readonly sourceSchema: typeof DATASET_SCHEMA
  readonly targetSchema: typeof PYTHON_TRAINING_SCHEMA
  readonly silentConversion: false
  readonly canCarry: readonly string[]
  readonly cannotCarry: readonly string[]
}

export interface ViewFileEntry {
  readonly path: string
  readonly rows: number
  readonly contentSha256: string
}

export interface ViewManifest {
  readonly schemaVersion: typeof TRAINING_VIEW_SCHEMA
  readonly datasetSchema: typeof DATASET_SCHEMA
  readonly split: GameRow['split'] | 'all'
  readonly views: number
  readonly files: readonly ViewFileEntry[]
}

function reject(detail: string): never {
  throw new SchemaError(`training view: ${detail}`)
}

export function acceptDatasetSchema(version: unknown): typeof DATASET_SCHEMA {
  if (version === DATASET_SCHEMA) return DATASET_SCHEMA
  if (version === 'literature-dataset/1' || version === 1 || version === '1') {
    reject(
      'literature-dataset/1 is not accepted; silent conversion would lose /2 fields',
    )
  }
  reject(`unsupported dataset schema ${String(version)}`)
}

export function acceptTrainingViewSchema(
  version: unknown,
): typeof TRAINING_VIEW_SCHEMA {
  if (version === TRAINING_VIEW_SCHEMA) return TRAINING_VIEW_SCHEMA
  if (version === PREVIOUS_TRAINING_VIEW_SCHEMA) {
    reject(
      'literature-training-view/2 is not accepted; version 3 carries decision metadata outside the actor input',
    )
  }
  if (version === PYTHON_TRAINING_SCHEMA || version === '1') {
    reject('Python schema version 1 is not accepted')
  }
  reject(`unsupported training view schema ${String(version)}`)
}

export function readDatasetSchema(directory: string): typeof DATASET_SCHEMA {
  const manifest = JSON.parse(
    readFileSync(join(directory, 'manifest.json'), 'utf8'),
  ) as { schemaVersion?: unknown }
  return acceptDatasetSchema(manifest.schemaVersion)
}

export function pythonV1CarryReport(): PythonV1CarryReport {
  return {
    sourceSchema: DATASET_SCHEMA,
    targetSchema: PYTHON_TRAINING_SCHEMA,
    silentConversion: false,
    canCarry: [
      'gameId',
      'difficulty',
      'canonical card and seat identifiers',
      'authorized own hand',
    ],
    cannotCarry: [
      'schemaVersion literature-dataset/2',
      'remainingMs and logical decision time',
      'own_ballot private events',
      'own_declaration private events',
      'retainedEvents and retainedSeatEvents snapshots',
      'partial-memory missingLater and omitted requestsAgo',
      'unknown declaration pacing',
      'dealGroupId split isolation',
      'tactical_holdout split',
      'censored truncated outcomes',
      'memoryVersion and beliefProvider',
      'ego-relative actor history',
      'literature-tactical/1 sidecar rows',
      'decision metadata outside the actor input',
    ],
  }
}

export function toPythonSchemaV1(): never {
  const report = pythonV1CarryReport()
  reject(
    `refusing silent conversion to schema ${report.targetSchema}; cannot carry ${report.cannotCarry.join(', ')}`,
  )
}

export async function* loadTrainingViews(
  directory: string,
  selection: Selection,
): AsyncGenerator<TrainingView> {
  readDatasetSchema(directory)
  if (selection.split === 'tactical_holdout') return

  const games = new Map<string, GameRow>()
  for (let shard = 0; shard < shardCountOf(directory); shard += 1) {
    const reader = gameReader(directory, 'games', shard)
    try {
      for (;;) {
        const gameId = await reader.nextGameId()
        if (gameId === null) break
        const [game] = await reader.take(gameId)
        if (game) games.set(gameId, game)
      }
      await reader.expectEnd()
    } finally {
      await reader.close()
    }
  }

  for await (const example of loadTrainingExamples(directory, selection)) {
    const game = games.get(example.targets.gameId)
    if (!game) reject('training example has no game row')
    if (game.split === 'tactical_holdout') continue
    yield viewOf(example, game, example.decisionId)
  }
}

const EXPORT_SPLITS = ['train', 'validation', 'test'] as const

async function* selectedViews(
  directory: string,
  split: GameRow['split'] | 'all',
): AsyncGenerator<TrainingView> {
  if (split === 'tactical_holdout') {
    reject('tactical_holdout is never exported for training')
  }
  const splits =
    split === 'all' ? EXPORT_SPLITS : ([split] as readonly GameRow['split'][])
  for (const current of splits) {
    yield* loadTrainingViews(directory, { split: current })
  }
}

/** Streams one JSONL file. The whole export is never held in memory. */
export async function writeTrainingViews(
  directory: string,
  outFile: string,
  split: GameRow['split'] | 'all' = 'all',
): Promise<number> {
  if (split === 'tactical_holdout') {
    reject('tactical_holdout is never exported for training')
  }
  mkdirSync(dirname(outFile), { recursive: true })
  const temporary = `${outFile}.tmp`
  const stream = createWriteStream(temporary)
  let count = 0
  try {
    for await (const view of selectedViews(directory, split)) {
      const line = `${canonicalJson(view)}\n`
      if (!stream.write(line)) {
        await new Promise<void>((resolve) => stream.once('drain', resolve))
      }
      count += 1
    }
    await new Promise<void>((resolve, rejectWrite) => {
      stream.end(() => resolve())
      stream.on('error', rejectWrite)
    })
    renameSync(temporary, outFile)
  } catch (error) {
    await new Promise<void>((resolve) => {
      stream.close(() => resolve())
    })
    rmSync(temporary, { force: true })
    throw error
  }
  return count
}

/** Writes gzip view parts and a checksum manifest. */
export async function writeTrainingViewDirectory(
  directory: string,
  outDir: string,
  split: GameRow['split'] | 'all' = 'all',
): Promise<ViewManifest> {
  requireEmptyOutput(outDir, 'view')
  const temporary = createWorkingDirectory(outDir)
  const files: ViewFileEntry[] = []
  let count = 0
  let part = 0
  let current: ReturnType<typeof openPart> | null = null
  const openPart = () => {
    const path = `part-${String(part).padStart(5, '0')}.jsonl.gz`
    const gzip = createGzip()
    const output = createWriteStream(join(temporary, path))
    const done = new Promise<void>((resolve, rejectWrite) => {
      output.on('finish', resolve)
      output.on('error', rejectWrite)
      gzip.on('error', rejectWrite)
    })
    done.catch(() => {})
    gzip.pipe(output)
    return { path, gzip, output, done, rows: 0, digest: createHash('sha256') }
  }
  const flush = async () => {
    if (!current) return
    const open = current
    current = null
    open.gzip.end()
    await open.done
    files.push({
      path: open.path,
      rows: open.rows,
      contentSha256: open.digest.digest('hex'),
    })
    part += 1
  }
  try {
    for await (const view of selectedViews(directory, split)) {
      current ??= openPart()
      const line = `${canonicalJson(view)}\n`
      current.digest.update(line)
      current.rows += 1
      count += 1
      if (!current.gzip.write(line)) {
        const gzip = current.gzip
        await Promise.race([
          new Promise<void>((resolve) => gzip.once('drain', resolve)),
          current.done,
        ])
      }
      if (current.rows >= VIEW_PART_ROWS) await flush()
    }
    await flush()
    const manifest: ViewManifest = {
      schemaVersion: TRAINING_VIEW_SCHEMA,
      datasetSchema: DATASET_SCHEMA,
      split,
      views: count,
      files,
    }
    writeFileSync(
      join(temporary, 'manifest.json'),
      `${JSON.stringify(manifest, null, 2)}\n`,
    )
    publishDirectory(temporary, outDir)
    return manifest
  } catch (error) {
    if (current) {
      const open = current
      open.gzip.destroy()
      await new Promise<void>((resolve) => open.output.close(() => resolve()))
    }
    rmSync(temporary, { recursive: true, force: true })
    throw error
  }
}

function viewOf(
  example: TrainingExample,
  game: GameRow,
  decisionId: string,
): TrainingView {
  return {
    schemaVersion: TRAINING_VIEW_SCHEMA,
    datasetSchema: DATASET_SCHEMA,
    gameId: game.gameId,
    dealGroupId: game.dealGroupId,
    split: game.split,
    provenance: game.provenance,
    termination: game.termination,
    truncated: game.termination === 'truncated',
    decisionId,
    input: example.input,
    targets: example.targets,
    metadata: example.metadata,
  }
}
