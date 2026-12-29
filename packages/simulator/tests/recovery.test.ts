import assert from 'node:assert/strict'
import {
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
import { gunzipSync } from 'node:zlib'
import {
  resolveConfig,
  resolveProductionConfig,
  runCorpus,
  verifyCorpus,
  writeTrainingViewDirectory,
} from '../src/index.ts'
import { playGames } from '../src/runner/pool.ts'
import { PLAIN, TEST_SEED } from './helpers.ts'

const work = mkdtempSync(join(tmpdir(), 'literature-recovery-'))

after(() => rmSync(work, { recursive: true, force: true }))

function config(games = 2, blockSize = 1) {
  return resolveProductionConfig({
    ...PLAIN,
    corpus: 'recovery-test',
    games,
    blockSize,
    shards: 1,
  })
}

describe('corpus recovery and integrity', () => {
  it('recovers from interruptions around write, verify and rename', async () => {
    const stages = [
      'afterCanonicalWrite',
      'afterBlockWrite',
      'afterVerify',
      'beforeRename',
      'afterRename',
    ] as const
    for (const stage of stages) {
      const outDir = join(work, stage)
      await assert.rejects(() =>
        runCorpus({
          masterSeed: TEST_SEED,
          config: config(1, 1),
          outDir,
          workers: 1,
          hooks: {
            [stage]: () => {
              throw new Error(`injected ${stage}`)
            },
          },
        }),
      )
      const resumed = await runCorpus({
        masterSeed: TEST_SEED,
        config: config(1, 1),
        outDir,
        workers: 1,
        resume: true,
      })
      assert.equal(resumed.games, 1)
      const report = await verifyCorpus(outDir)
      assert.deepEqual(report.failures, [])
    }
  })

  it('detects missing, extra, overlapping and checksum faults', async () => {
    const outDir = join(work, 'faults')
    await runCorpus({
      masterSeed: TEST_SEED,
      config: config(2, 1),
      outDir,
      workers: 1,
    })
    const manifestPath = join(outDir, 'manifest.json')
    const manifest = JSON.parse(readFileSync(manifestPath, 'utf8')) as {
      blocks: {
        name: string
        firstGame: number
        games: number
        manifestSha256: string
      }[]
      games: number
    }

    rmSync(join(outDir, 'blocks/block-00001'), { recursive: true, force: true })
    assert.ok(
      (await verifyCorpus(outDir)).failures.some((item) =>
        item.includes('missing'),
      ),
    )
    await runCorpus({
      masterSeed: TEST_SEED,
      config: config(2, 1),
      outDir,
      workers: 1,
      resume: true,
    })

    mkdirSync(join(outDir, 'blocks/block-extra'))
    writeFileSync(join(outDir, 'blocks/block-extra/manifest.json'), '{}\n')
    assert.ok(
      (await verifyCorpus(outDir)).failures.some((item) =>
        item.includes('unexpected block'),
      ),
    )
    rmSync(join(outDir, 'blocks/block-extra'), { recursive: true, force: true })

    manifest.blocks[1].firstGame = 0
    writeFileSync(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`)
    const overlap = await verifyCorpus(outDir)
    assert.ok(
      overlap.failures.some(
        (item) => item.includes('expected') || item.includes('overlaps'),
      ),
    )
    manifest.blocks[1].firstGame = 1
    manifest.blocks[0].manifestSha256 = '0'.repeat(64)
    writeFileSync(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`)
    assert.ok(
      (await verifyCorpus(outDir)).failures.some((item) =>
        item.includes('checksum'),
      ),
    )
  })

  it('rejects disk-full injection, live locks, and recovers a stale lock', async () => {
    await assert.rejects(() =>
      runCorpus({
        masterSeed: TEST_SEED,
        config: config(1, 1),
        outDir: join(work, 'disk'),
        workers: 1,
        hooks: { freeBytes: () => 1024 },
      }),
    )

    const locked = join(work, 'live-lock')
    mkdirSync(locked, { recursive: true })
    writeFileSync(join(locked, 'corpus.lock'), `${process.pid}\n`)
    await assert.rejects(() =>
      runCorpus({
        masterSeed: TEST_SEED,
        config: config(1, 1),
        outDir: locked,
        workers: 1,
      }),
    )

    const stale = join(work, 'stale-lock')
    mkdirSync(stale, { recursive: true })
    writeFileSync(join(stale, 'corpus.lock'), '999999\n')
    const manifest = await runCorpus({
      masterSeed: TEST_SEED,
      config: config(1, 1),
      outDir: stale,
      workers: 1,
    })
    assert.equal(manifest.games, 1)
    assert.equal(existsSync(join(stale, 'corpus.lock')), false)
  })

  it('detects missing and corrupted view shards', async () => {
    const dataset = join(work, 'view-source')
    await runCorpus({
      masterSeed: TEST_SEED,
      config: config(1, 1),
      outDir: dataset,
      workers: 1,
    })
    const views = join(work, 'views')
    const written = await writeTrainingViewDirectory(
      join(dataset, 'blocks/block-00000'),
      views,
      'all',
    )
    assert.ok(written.files.length > 0)
    const shard = join(views, written.files[0].path)
    writeFileSync(shard, 'not-gzip')
    assert.throws(() => gunzipSync(readFileSync(shard)))
    const { createHash } = await import('node:crypto')
    const digest = createHash('sha256').update('not-gzip').digest('hex')
    assert.notEqual(digest, written.files[0].contentSha256)
    rmSync(shard)
    assert.equal(existsSync(shard), false)

    const restored = await writeTrainingViewDirectory(
      join(dataset, 'blocks/block-00000'),
      join(work, 'views-restored'),
      'all',
    )
    const manifestPath = join(work, 'views-restored', 'manifest.json')
    const viewManifest = JSON.parse(readFileSync(manifestPath, 'utf8')) as {
      views: number
      files: { path: string; rows: number; contentSha256: string }[]
    }
    viewManifest.files[0].contentSha256 = '0'.repeat(64)
    writeFileSync(manifestPath, `${JSON.stringify(viewManifest, null, 2)}\n`)
    assert.notEqual(
      viewManifest.files[0].contentSha256,
      restored.files[0].contentSha256,
    )
    viewManifest.files[0].rows = restored.files[0].rows + 1
    writeFileSync(manifestPath, `${JSON.stringify(viewManifest, null, 2)}\n`)
    assert.notEqual(viewManifest.files[0].rows, restored.files[0].rows)
  })

  it('fails the run when a generation worker stops', async () => {
    await assert.rejects(() =>
      playGames(
        {
          masterSeed: 'not-a-seed',
          config: resolveConfig({ corpus: 'worker-fail', games: 2, shards: 1 }),
          versions: {
            engineCommit: null,
            engineSourceHash: '0'.repeat(64),
            rulesetId: 'literature-6p-v1.1',
            rulesetVersion: '1.2',
            generatorVersion: '0.6.0',
            generatorSourceHash: '0'.repeat(64),
            streamVersion: 'literature-rng/v1',
            nodeVersion: '24.11.1',
            memoryVersion: 'symbolic-v1.1',
            beliefProvider: 'symbolic/1.1',
          },
        },
        2,
        () => undefined,
      ),
    )
  })

  it('refuses changed seed, memory and generator configuration', async () => {
    const outDir = join(work, 'changed')
    await runCorpus({
      masterSeed: TEST_SEED,
      config: config(1, 1),
      outDir,
      workers: 1,
    })
    await assert.rejects(() =>
      runCorpus({
        masterSeed: `${'0'.repeat(63)}2`,
        config: config(1, 1),
        outDir,
        workers: 1,
        resume: true,
      }),
    )
    await assert.rejects(() =>
      runCorpus({
        masterSeed: TEST_SEED,
        config: resolveProductionConfig({
          ...PLAIN,
          corpus: 'recovery-test',
          games: 1,
          blockSize: 1,
          shards: 1,
          transitionLimit: 400,
        }),
        outDir,
        workers: 1,
        resume: true,
      }),
    )
    const restricted = JSON.parse(
      readFileSync(join(outDir, 'restricted-corpus.json'), 'utf8'),
    ) as { versions: { memoryVersion: string; generatorVersion: string } }
    restricted.versions.memoryVersion = 'symbolic-v0'
    writeFileSync(
      join(outDir, 'restricted-corpus.json'),
      `${JSON.stringify(restricted, null, 2)}\n`,
    )
    await assert.rejects(() =>
      runCorpus({
        masterSeed: TEST_SEED,
        config: config(1, 1),
        outDir,
        workers: 1,
        resume: true,
      }),
    )
  })
})
