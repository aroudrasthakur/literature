import assert from 'node:assert/strict'
import {
  cpSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { after, describe, it } from 'node:test'
import {
  resolveProductionConfig,
  runCorpus,
  verifyCorpus,
} from '../src/index.ts'
import { PLAIN, TEST_SEED } from './helpers.ts'

const work = mkdtempSync(join(tmpdir(), 'literature-resume-'))

after(() => rmSync(work, { recursive: true, force: true }))

function gamesConfig(corpus: string, games = 2, blockSize = 1) {
  return resolveProductionConfig({
    ...PLAIN,
    corpus,
    games,
    blockSize,
    shards: 1,
  })
}

function actionConfig(
  corpus: string,
  playerActions: number,
  blockSize: number,
) {
  return resolveProductionConfig({
    ...PLAIN,
    corpus,
    playerActions,
    blockSize,
    shards: 1,
  })
}

describe('resume integrity and action accounting', () => {
  it('rejects a falsified ACT count and a copied foreign block', async () => {
    const outDir = join(work, 'falsified')
    await runCorpus({
      masterSeed: TEST_SEED,
      config: gamesConfig('resume-a'),
      outDir,
      workers: 1,
    })
    const blockManifest = join(outDir, 'blocks/block-00000/manifest.json')
    const stats = JSON.parse(readFileSync(blockManifest, 'utf8')) as {
      stats: { dispositions: { ACT: number } }
    }
    stats.stats.dispositions.ACT += 7
    writeFileSync(blockManifest, `${JSON.stringify(stats, null, 2)}\n`)
    const falsified = await verifyCorpus(outDir)
    assert.ok(falsified.failures.length > 0)

    const source = join(work, 'foreign-source')
    await runCorpus({
      masterSeed: TEST_SEED,
      config: gamesConfig('resume-b'),
      outDir: source,
      workers: 1,
    })
    const target = join(work, 'foreign-target')
    await runCorpus({
      masterSeed: TEST_SEED,
      config: gamesConfig('resume-c'),
      outDir: target,
      workers: 1,
    })
    rmSync(join(target, 'manifest.json'))
    rmSync(join(target, 'blocks/block-00000'), { recursive: true, force: true })
    cpSync(
      join(source, 'blocks/block-00000'),
      join(target, 'blocks/block-00000'),
      {
        recursive: true,
      },
    )
    await assert.rejects(() =>
      runCorpus({
        masterSeed: TEST_SEED,
        config: gamesConfig('resume-c'),
        outDir: target,
        workers: 1,
        resume: true,
      }),
    )
  })

  it('rejects a different seed, a wrong range and a completed resume', async () => {
    const seeded = join(work, 'seeded')
    await runCorpus({
      masterSeed: TEST_SEED,
      config: gamesConfig('resume-seed'),
      outDir: seeded,
      workers: 1,
    })
    rmSync(join(seeded, 'manifest.json'))
    const restricted = JSON.parse(
      readFileSync(
        join(seeded, 'blocks/block-00000/restricted/manifest.json'),
        'utf8',
      ),
    ) as { masterSeed: string }
    restricted.masterSeed = `${'0'.repeat(63)}2`
    writeFileSync(
      join(seeded, 'blocks/block-00000/restricted/manifest.json'),
      `${JSON.stringify(restricted, null, 2)}\n`,
    )
    await assert.rejects(() =>
      runCorpus({
        masterSeed: TEST_SEED,
        config: gamesConfig('resume-seed'),
        outDir: seeded,
        workers: 1,
        resume: true,
      }),
    )

    const ranged = join(work, 'ranged')
    await runCorpus({
      masterSeed: TEST_SEED,
      config: gamesConfig('resume-range', 2, 1),
      outDir: ranged,
      workers: 1,
    })
    rmSync(join(ranged, 'manifest.json'))
    rmSync(join(ranged, 'blocks/block-00000'), { recursive: true, force: true })
    cpSync(
      join(ranged, 'blocks/block-00001'),
      join(ranged, 'blocks/block-00000'),
      {
        recursive: true,
      },
    )
    await assert.rejects(() =>
      runCorpus({
        masterSeed: TEST_SEED,
        config: gamesConfig('resume-range', 2, 1),
        outDir: ranged,
        workers: 1,
        resume: true,
      }),
    )

    const complete = join(work, 'complete')
    const first = await runCorpus({
      masterSeed: TEST_SEED,
      config: actionConfig('resume-complete', 1, 1),
      outDir: complete,
      workers: 1,
    })
    const again = await runCorpus({
      masterSeed: TEST_SEED,
      config: actionConfig('resume-complete', 1, 1),
      outDir: complete,
      workers: 1,
      resume: true,
    })
    assert.equal(again.games, first.games)
    assert.equal(again.playerActions, first.playerActions)
    assert.equal(
      existsSync(
        join(complete, `blocks/block-${String(first.games).padStart(5, '0')}`),
      ),
      false,
    )
  })

  it('recovers interrupted writes and refuses a live empty lock', async () => {
    const interrupted = join(work, 'manifest-interrupt')
    await runCorpus({
      masterSeed: TEST_SEED,
      config: gamesConfig('resume-manifest', 1, 1),
      outDir: interrupted,
      workers: 1,
    })
    rmSync(join(interrupted, 'manifest.json'))
    writeFileSync(join(interrupted, 'manifest.json.tmp'), '{')
    const resumed = await runCorpus({
      masterSeed: TEST_SEED,
      config: gamesConfig('resume-manifest', 1, 1),
      outDir: interrupted,
      workers: 1,
      resume: true,
    })
    assert.equal(resumed.games, 1)
    assert.equal(existsSync(join(interrupted, 'manifest.json')), true)

    const locked = join(work, 'empty-lock')
    mkdirSync(locked, { recursive: true })
    writeFileSync(join(locked, 'corpus.lock'), '')
    await assert.rejects(() =>
      runCorpus({
        masterSeed: TEST_SEED,
        config: gamesConfig('resume-lock', 1, 1),
        outDir: locked,
        workers: 1,
      }),
    )
  })

  it('reports whole-block overshoot and a target smaller than one block', async () => {
    const tiny = join(work, 'tiny-block')
    const manifest = await runCorpus({
      masterSeed: TEST_SEED,
      config: actionConfig('resume-tiny', 1, 2),
      outDir: tiny,
      workers: 1,
    })
    assert.equal(manifest.games, 2)
    assert.ok(manifest.playerActions >= 1)
    assert.equal(manifest.overshoot, manifest.playerActions - 1)
    const report = await verifyCorpus(tiny)
    assert.deepEqual(report.failures, [])
    assert.equal(report.playerActions, manifest.playerActions)
  })
})
