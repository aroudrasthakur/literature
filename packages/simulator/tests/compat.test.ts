import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { after, before, describe, it } from 'node:test'
import {
  acceptDatasetSchema,
  buildActorInput,
  deriveTables,
  generateDataset,
  loadActorInputs,
  loadTrainingExamples,
  loadTrainingViews,
  pythonV1CarryReport,
  resolveConfig,
  toPythonSchemaV1,
  TRAINING_VIEW_SCHEMA,
  writeTrainingViews,
} from '../src/index.ts'
import type { TrainingView } from '../src/index.ts'
import { playHoldoutGame } from '../src/scenarios/holdout.ts'
import { PLAIN, play, TEST_SEED } from './helpers.ts'

const work = mkdtempSync(join(tmpdir(), 'literature-compat-'))
const completeDir = join(work, 'complete')
const partialDir = join(work, 'partial')
const truncatedDir = join(work, 'truncated')
const SPLITS = ['train', 'validation', 'test'] as const

before(async () => {
  await generateDataset({
    masterSeed: TEST_SEED,
    config: resolveConfig({ ...PLAIN, corpus: 'compat', games: 4, shards: 1 }),
    outDir: completeDir,
    workers: 1,
  })
  await generateDataset({
    masterSeed: TEST_SEED,
    config: resolveConfig({
      ...PLAIN,
      corpus: 'compat-partial',
      games: 3,
      shards: 1,
      difficulty: { kind: 'fixed', rating: 40 },
    }),
    outDir: partialDir,
    workers: 1,
  })
  await generateDataset({
    masterSeed: TEST_SEED,
    config: resolveConfig({
      ...PLAIN,
      corpus: 'compat-trunc',
      games: 2,
      shards: 1,
      transitionLimit: 20,
    }),
    outDir: truncatedDir,
    workers: 1,
  })
})

after(() => rmSync(work, { recursive: true, force: true }))

async function allViews(directory: string): Promise<TrainingView[]> {
  const views: TrainingView[] = []
  for (const split of SPLITS) {
    for await (const view of loadTrainingViews(directory, { split })) {
      views.push(view)
    }
  }
  return views
}

describe('dataset contract adapter', () => {
  it('accepts literature-dataset/2 and rejects other versions', () => {
    assert.equal(
      acceptDatasetSchema('literature-dataset/2'),
      'literature-dataset/2',
    )
    assert.throws(() => acceptDatasetSchema('literature-dataset/1'))
    assert.throws(() => acceptDatasetSchema(1))
    assert.throws(() => acceptDatasetSchema('literature-dataset/3'))
  })

  it('loads real version 2 records into a lossless training view', async () => {
    const views = await allViews(completeDir)
    assert.ok(views.length > 0)
    assert.equal(views[0]?.schemaVersion, TRAINING_VIEW_SCHEMA)
    assert.equal(views[0]?.datasetSchema, 'literature-dataset/2')
    assert.equal((views[0]?.input.remainingMs ?? 0) > 0, true)
    assert.ok(views[0]?.dealGroupId)
    assert.equal(views[0]?.targets.gameId, views[0]?.gameId)
    const examples = []
    for (const split of SPLITS) {
      for await (const example of loadTrainingExamples(completeDir, {
        split,
      })) {
        examples.push(example)
      }
    }
    assert.equal(views.length, examples.length)
  })

  it('refuses silent conversion to Python schema version 1', async () => {
    const report = pythonV1CarryReport()
    assert.equal(report.silentConversion, false)
    assert.ok(report.cannotCarry.includes('own_ballot private events'))
    assert.ok(
      report.cannotCarry.includes('remainingMs and logical decision time'),
    )
    const views = await allViews(completeDir)
    assert.ok(views[0])
    assert.throws(() => toPythonSchemaV1(), /refusing silent conversion/)
  })

  it('reconstructs stored actor inputs identically', async () => {
    const { replay } = play(3)
    const tables = deriveTables(replay, 'compat')
    for (const row of tables.actor_inputs) {
      const rebuilt = buildActorInput(
        row,
        tables.public_events,
        tables.seat_events,
      )
      assert.deepEqual(
        rebuilt,
        buildActorInput(row, tables.public_events, tables.seat_events),
      )
      assert.ok(rebuilt.legalActions)
      assert.ok(Array.isArray(rebuilt.ownHand))
    }
    const loaded = []
    for await (const game of loadActorInputs(completeDir, 0)) {
      loaded.push(...game.decisions)
    }
    assert.ok(loaded.length > 0)
    assert.ok(loaded[0]?.input.history.length)
  })

  it('keeps complete memory complete and forgotten events unavailable', async () => {
    const complete = []
    for await (const game of loadActorInputs(completeDir, 0)) {
      complete.push(...game.decisions)
    }
    assert.ok(
      complete.every((decision) =>
        decision.input.history.every((entry) => entry.missingLater === 0),
      ),
    )
    const partial = []
    for await (const game of loadActorInputs(partialDir, 0)) {
      partial.push(...game.decisions)
    }
    assert.ok(partial.length > 0)
    const forgotten = partial.find((decision) =>
      decision.input.history.some((entry) => entry.missingLater > 0),
    )
    if (forgotten) {
      assert.ok(
        forgotten.input.history.every(
          (entry) =>
            entry.missingLater === 0 || entry.requestsAgo === undefined,
        ),
      )
    }
  })

  it('keeps legal masks, finished outcomes and censored truncation', async () => {
    const views = await allViews(completeDir)
    assert.ok(views.every((view) => view.input.legalActions))
    assert.ok(
      views.every((view) =>
        ['win', 'loss', 'censored'].includes(view.targets.outcome),
      ),
    )
    const truncated = await allViews(truncatedDir)
    assert.ok(truncated.length > 0)
    assert.ok(truncated.every((view) => view.truncated))
    assert.ok(truncated.every((view) => view.targets.outcome === 'censored'))
  })

  it('excludes the tactical holdout and privileged actor fields', async () => {
    const holdout = playHoldoutGame({ masterSeed: TEST_SEED, index: 0 })
    const tables = deriveTables(holdout.replay, 'salt')
    assert.equal(tables.games[0]?.split, 'tactical_holdout')
    const loaded = []
    for await (const view of loadTrainingViews(completeDir, {
      split: 'tactical_holdout',
    })) {
      loaded.push(view)
    }
    assert.equal(loaded.length, 0)
    const views = await allViews(completeDir)
    const text = JSON.stringify(views[0]?.input)
    assert.equal(text.includes('tacticalEstimate'), false)
    assert.equal(text.includes('trueOwners'), false)
    assert.equal(text.includes('"hands"'), false)
  })

  it('rejects a missing required field and an invalid seat identifier', () => {
    const { replay } = play(4)
    const tables = deriveTables(replay, 'compat')
    const row = tables.actor_inputs[0]
    assert.ok(row)
    assert.throws(() =>
      buildActorInput(
        { ...row, ownHand: undefined as unknown as typeof row.ownHand },
        tables.public_events,
        tables.seat_events,
      ),
    )
    assert.throws(() =>
      buildActorInput(
        { ...row, seatId: 'Z9' as typeof row.seatId },
        tables.public_events,
        tables.seat_events,
      ),
    )
  })

  it('exports literature-training-view/3 JSONL and never the holdout', async () => {
    const outFile = join(work, 'views.jsonl')
    const count = await writeTrainingViews(completeDir, outFile, 'all')
    assert.ok(count > 0)
    const rows = readFileSync(outFile, 'utf8')
      .trim()
      .split('\n')
      .map((line) => JSON.parse(line) as TrainingView)
    assert.equal(rows.length, count)
    assert.equal(rows[0]?.schemaVersion, TRAINING_VIEW_SCHEMA)
    assert.equal(rows[0]?.metadata.informationRegime, 'authorized')
    assert.equal(JSON.stringify(rows[0]?.input).includes('policyId'), false)
    assert.ok(rows[0]?.dealGroupId)
    assert.ok(rows.every((row) => row.split !== 'tactical_holdout'))
    assert.ok(
      rows.every((row) =>
        ['win', 'loss', 'censored'].includes(row.targets.outcome),
      ),
    )
    await assert.rejects(() =>
      writeTrainingViews(
        completeDir,
        join(work, 'holdout.jsonl'),
        'tactical_holdout',
      ),
    )
  })
})
