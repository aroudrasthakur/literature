/**
 * Versioned training view over literature-dataset/2.
 *
 * The seven simulator tables stay canonical. This adapter reconstructs actor
 * inputs and targets without rewriting histories per decision. It refuses to
 * emit Python schema-version 1 records, because that conversion would drop
 * authorized fields.
 */
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { canonicalJson } from '../record/canonical.ts'
import { DATASET_SCHEMA, SchemaError } from '../record/schema.ts'
import type { GameRow } from '../record/schema.ts'
import type { ActorInput } from './actor.ts'
import { gameReader, shardCountOf } from './read.ts'
import { loadTrainingExamples } from './training.ts'
import type { Selection, Targets, TrainingExample } from './training.ts'

export const TRAINING_VIEW_SCHEMA = 'literature-training-view/2'
export const PYTHON_TRAINING_SCHEMA = 1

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
}

export interface PythonV1CarryReport {
  readonly sourceSchema: typeof DATASET_SCHEMA
  readonly targetSchema: typeof PYTHON_TRAINING_SCHEMA
  readonly silentConversion: false
  readonly canCarry: readonly string[]
  readonly cannotCarry: readonly string[]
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

export async function writeTrainingViews(
  directory: string,
  outFile: string,
  split: GameRow['split'] | 'all' = 'all',
): Promise<number> {
  if (split === 'tactical_holdout') {
    reject('tactical_holdout is never exported for training')
  }
  const splits =
    split === 'all' ? EXPORT_SPLITS : ([split] as readonly GameRow['split'][])
  const lines: string[] = []
  for (const current of splits) {
    for await (const view of loadTrainingViews(directory, { split: current })) {
      lines.push(canonicalJson(view))
    }
  }
  mkdirSync(dirname(outFile), { recursive: true })
  writeFileSync(outFile, lines.length === 0 ? '' : `${lines.join('\n')}\n`)
  return lines.length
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
  }
}
