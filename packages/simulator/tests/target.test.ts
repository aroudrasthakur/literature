import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { after, describe, it } from 'node:test'
import {
  corpusStatistics,
  exportCorpusViews,
  resolveProductionConfig,
  runCorpus,
  verifyCorpus,
} from '../src/index.ts'
import { PLAIN, TEST_SEED } from './helpers.ts'

const work = mkdtempSync(join(tmpdir(), 'literature-target-'))

after(() => rmSync(work, { recursive: true, force: true }))

function targetConfig(
  playerActions: number,
  blockSize: number,
  extra: Record<string, unknown> = {},
) {
  return resolveProductionConfig({
    ...PLAIN,
    corpus: 'target-test',
    playerActions,
    blockSize,
    shards: 1,
    ...extra,
  })
}

async function generate(
  name: string,
  playerActions: number,
  blockSize: number,
  workers = 1,
) {
  const outDir = join(work, name)
  const manifest = await runCorpus({
    masterSeed: TEST_SEED,
    config: targetConfig(playerActions, blockSize),
    outDir,
    workers,
  })
  return { outDir, manifest }
}

describe('player-action target', () => {
  it('rejects zero, negative and non-integer targets', () => {
    assert.throws(() => targetConfig(0, 1))
    assert.throws(() =>
      resolveProductionConfig({
        ...PLAIN,
        playerActions: -4,
        blockSize: 1,
      }),
    )
    assert.throws(() =>
      resolveProductionConfig({
        ...PLAIN,
        playerActions: 1.5,
        blockSize: 1,
      }),
    )
  })

  it('rejects conflicting game and action targets', () => {
    assert.throws(() =>
      resolveProductionConfig({
        ...PLAIN,
        games: 4,
        playerActions: 10,
        blockSize: 2,
      }),
    )
  })

  it('keeps a complete game when the target is smaller than one game', async () => {
    const { outDir, manifest } = await generate('tiny', 1, 1)
    assert.equal(manifest.games, 1)
    assert.ok(manifest.playerActions >= 1)
    assert.equal(manifest.overshoot, manifest.playerActions - 1)
    const report = await verifyCorpus(outDir)
    assert.deepEqual(report.failures, [])
    assert.equal(report.playerActions, manifest.playerActions)
  })

  it('stops at a game boundary and overshoots only by complete games', async () => {
    const first = await generate('one-game', 1, 1)
    const exact = first.manifest.playerActions
    const boundary = await generate('boundary', exact, 1)
    assert.equal(boundary.manifest.games, 1)
    assert.equal(boundary.manifest.playerActions, exact)
    assert.equal(boundary.manifest.overshoot, 0)

    const during = await generate('during', exact + 1, 1)
    assert.equal(during.manifest.games, 2)
    assert.ok(during.manifest.playerActions >= exact + 1)
    assert.ok(during.manifest.overshoot >= 0)
  })

  it('crosses a block and still keeps complete games', async () => {
    const first = await generate('block-one', 1, 1)
    const crossed = await generate(
      'block-cross',
      first.manifest.playerActions + 1,
      2,
    )
    assert.ok(crossed.manifest.games >= 2)
    assert.equal(crossed.manifest.games % 2, 0)
    assert.ok(
      crossed.manifest.playerActions >= first.manifest.playerActions + 1,
    )
    const stats = await corpusStatistics(crossed.outDir)
    assert.equal(stats.playerActions, crossed.manifest.playerActions)
    assert.equal(stats.games, crossed.manifest.games)
  })

  it('matches one worker and two workers, including completion order', async () => {
    const one = await generate('workers-1', 1, 1, 1)
    const two = await generate('workers-2', 1, 1, 2)
    assert.equal(one.manifest.games, two.manifest.games)
    assert.equal(one.manifest.playerActions, two.manifest.playerActions)
    const left = JSON.parse(
      readFileSync(
        join(one.outDir, 'blocks/block-00000/manifest.json'),
        'utf8',
      ),
    ) as { stats: { games: number } }
    const right = JSON.parse(
      readFileSync(
        join(two.outDir, 'blocks/block-00000/manifest.json'),
        'utf8',
      ),
    ) as { stats: { games: number } }
    assert.equal(left.stats.games, right.stats.games)
  })

  it('resumes before and after the target is reached', async () => {
    const first = await generate('resume-source', 1, 1)
    const target = first.manifest.playerActions + 1
    const partial = join(work, 'resume-partial')
    await runCorpus({
      masterSeed: TEST_SEED,
      config: targetConfig(target, 1),
      outDir: partial,
      workers: 1,
    })
    const complete = JSON.parse(
      readFileSync(join(partial, 'manifest.json'), 'utf8'),
    ) as { games: number; playerActions: number }
    rmSync(join(partial, 'manifest.json'))
    rmSync(join(partial, 'blocks/block-00001'), {
      recursive: true,
      force: true,
    })
    const resumed = await runCorpus({
      masterSeed: TEST_SEED,
      config: targetConfig(target, 1),
      outDir: partial,
      workers: 1,
      resume: true,
    })
    assert.equal(resumed.games, complete.games)
    assert.equal(resumed.playerActions, complete.playerActions)

    const again = await runCorpus({
      masterSeed: TEST_SEED,
      config: targetConfig(target, 1),
      outDir: partial,
      workers: 1,
      resume: true,
    })
    assert.equal(again.playerActions, resumed.playerActions)
  })

  it('excludes WAIT records and counts truncated ACT rows', async () => {
    const waiting = await generate('wait', 1, 1)
    const stats = JSON.parse(
      readFileSync(
        join(waiting.outDir, 'blocks/block-00000/manifest.json'),
        'utf8',
      ),
    ) as { stats: { decisions: number; dispositions: Record<string, number> } }
    assert.equal(
      waiting.manifest.playerActions,
      stats.stats.dispositions.ACT ?? 0,
    )
    assert.ok(waiting.manifest.playerActions <= stats.stats.decisions)

    const truncatedDir = join(work, 'truncated')
    const truncated = await runCorpus({
      masterSeed: TEST_SEED,
      config: targetConfig(1, 1, { transitionLimit: 20 }),
      outDir: truncatedDir,
      workers: 1,
    })
    const truncatedStats = await corpusStatistics(truncatedDir)
    assert.ok(truncatedStats.truncated >= 0)
    assert.equal(truncated.playerActions, truncatedStats.playerActions)
    assert.ok(truncated.playerActions >= 1)
  })

  it('refuses a changed target on resume and keeps unique games', async () => {
    const { outDir, manifest } = await generate('unique', 1, 1)
    await assert.rejects(() =>
      runCorpus({
        masterSeed: TEST_SEED,
        config: targetConfig(manifest.playerActions + 50, 1),
        outDir,
        workers: 1,
        resume: true,
      }),
    )
    const report = await verifyCorpus(outDir)
    assert.deepEqual(report.failures, [])
    assert.equal(report.games, manifest.games)
  })

  it('exports the same player-action count that the manifest records', async () => {
    const { outDir, manifest } = await generate('export-count', 1, 1)
    const views = join(work, 'export-count-views')
    const exported = await exportCorpusViews(outDir, views, 'all')
    assert.equal(exported.views, manifest.playerActions)
    const stats = await corpusStatistics(outDir)
    assert.equal(stats.playerActions, exported.views)
  })
})
