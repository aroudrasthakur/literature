import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import {
  cpSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { after, describe, it } from 'node:test'
import {
  countDatasetReplayPasses,
  exportCorpusViews,
  mergeCorpora,
  mergeViews,
  resetDatasetReplayPasses,
  resolveProductionConfig,
  runCorpus,
  bindProvenanceIntegrity,
  validateViewDirectory,
  verifyCorpus,
} from '../src/index.ts'
import { PLAIN, TEST_SEED } from './helpers.ts'

const work = mkdtempSync(join(tmpdir(), 'literature-gate-'))

after(() => rmSync(work, { recursive: true, force: true }))

function production(
  corpus: string,
  extras: Record<string, unknown> = {},
  games = 2,
) {
  return resolveProductionConfig({
    ...PLAIN,
    corpus,
    games,
    blockSize: 1,
    shards: 1,
    ...extras,
  })
}

async function generate(
  name: string,
  corpus: string,
  extras: Record<string, unknown> = {},
  games = 2,
) {
  const outDir = join(work, name)
  const manifest = await runCorpus({
    masterSeed: TEST_SEED,
    config: production(corpus, extras, games),
    outDir,
    workers: 1,
  })
  return { outDir, manifest }
}

describe('distributed dataset release gate', () => {
  it('rejects incompatible independently generated resume blocks', async () => {
    const target = await generate('resume-target', 'gate-resume', {}, 1)
    rmSync(join(target.outDir, 'manifest.json'))
    const cases: [string, Record<string, unknown>][] = [
      ['policy', { rosterMix: [{ weight: 1, seats: ['heuristic-balanced'] }] }],
      [
        'mix',
        {
          rosterMix: [
            { weight: 1, teams: ['heuristic-balanced', 'heuristic-cautious'] },
          ],
        },
      ],
      ['rating', { difficulty: { kind: 'fixed', rating: 40 } }],
      ['limit', { transitionLimit: 400 }],
      [
        'think',
        {
          thinkingTimeMs: {
            question: { minMs: 10, medianMs: 20, maxMs: 30 },
          },
        },
      ],
      ['wait', { waitPerMille: { question: 20 } }],
      ['salt', { splitSalt: 'other-salt' }],
      ['shards', { shards: 2 }],
    ]
    for (const [name, extras] of cases) {
      const foreign = await generate(
        `foreign-${name}`,
        'gate-resume',
        extras,
        1,
      )
      rmSync(join(target.outDir, 'blocks/block-00000'), {
        recursive: true,
        force: true,
      })
      cpSync(
        join(foreign.outDir, 'blocks/block-00000'),
        join(target.outDir, 'blocks/block-00000'),
        { recursive: true },
      )
      await assert.rejects(() =>
        runCorpus({
          masterSeed: TEST_SEED,
          config: production('gate-resume', {}, 1),
          outDir: target.outDir,
          workers: 1,
          resume: true,
        }),
      )
    }

    const otherSeed = join(work, 'other-seed')
    await runCorpus({
      masterSeed: `${'0'.repeat(63)}2`,
      config: production('gate-resume', {}, 1),
      outDir: otherSeed,
      workers: 1,
    })
    rmSync(join(target.outDir, 'blocks/block-00000'), {
      recursive: true,
      force: true,
    })
    cpSync(
      join(otherSeed, 'blocks/block-00000'),
      join(target.outDir, 'blocks/block-00000'),
      {
        recursive: true,
      },
    )
    await assert.rejects(() =>
      runCorpus({
        masterSeed: TEST_SEED,
        config: production('gate-resume', {}, 1),
        outDir: target.outDir,
        workers: 1,
        resume: true,
      }),
    )
  })

  it('resumes with another worker count and regenerates only missing blocks', async () => {
    const outDir = join(work, 'resume-workers')
    await runCorpus({
      masterSeed: TEST_SEED,
      config: production('gate-workers', {}, 2),
      outDir,
      workers: 1,
      hooks: {
        afterRename: (block) => {
          if (block.index === 0) throw new Error('stop after first block')
        },
      },
    }).catch(() => undefined)
    const first = readFileSync(
      join(outDir, 'blocks/block-00000/manifest.json'),
      'utf8',
    )
    const resumed = await runCorpus({
      masterSeed: TEST_SEED,
      config: production('gate-workers', {}, 2),
      outDir,
      workers: 2,
      resume: true,
    })
    assert.equal(resumed.games, 2)
    assert.equal(
      readFileSync(join(outDir, 'blocks/block-00000/manifest.json'), 'utf8'),
      first,
    )
    const again = await runCorpus({
      masterSeed: TEST_SEED,
      config: production('gate-workers', {}, 2),
      outDir,
      workers: 2,
      resume: true,
    })
    assert.equal(again.games, 2)
    assert.equal(existsSync(join(outDir, 'blocks/block-00002')), false)
  })

  it('rejects incomplete, overlapping and mistargeted root manifests', async () => {
    const corpus = await generate('root-check', 'gate-root', {}, 2)
    const manifestPath = join(corpus.outDir, 'manifest.json')
    const original = readFileSync(manifestPath, 'utf8')
    const manifest = JSON.parse(original) as Record<string, unknown>

    writeFileSync(
      manifestPath,
      `${JSON.stringify({ ...manifest, schemaVersion: undefined }, null, 2)}\n`,
    )
    assert.ok((await verifyCorpus(corpus.outDir)).failures.length > 0)
    writeFileSync(manifestPath, original)

    writeFileSync(
      manifestPath,
      `${JSON.stringify({ ...manifest, schemaVersion: 'literature-production/0' }, null, 2)}\n`,
    )
    assert.ok(
      (await verifyCorpus(corpus.outDir)).failures.some((item) =>
        item.includes('schema'),
      ),
    )
    writeFileSync(manifestPath, original)

    rmSync(join(corpus.outDir, 'restricted-corpus.json'))
    assert.ok(
      (await verifyCorpus(corpus.outDir)).failures.some((item) =>
        item.includes('restricted'),
      ),
    )
  })

  it('merges portable sibling corpora, exports views and detects later source changes', async () => {
    const bundle = join(work, 'literature production')
    mkdirSync(bundle, { recursive: true })
    const first = join(bundle, 'pc1')
    const second = join(bundle, 'pc2')
    await runCorpus({
      masterSeed: TEST_SEED,
      config: production('gate-pc1', {}, 2),
      outDir: first,
      workers: 1,
    })
    await runCorpus({
      masterSeed: TEST_SEED,
      config: production('gate-pc2', {}, 2),
      outDir: second,
      workers: 1,
    })
    resetDatasetReplayPasses()
    const merged = join(bundle, 'merged')
    const manifest = await mergeCorpora([first, second], merged)
    const mergePasses = countDatasetReplayPasses()
    assert.ok(mergePasses <= 4)
    assert.equal(manifest.sources[0].path.includes(':'), false)
    assert.match(manifest.sources[0].path, /^\.\.\//)
    const moved = join(work, 'moved production')
    cpSync(bundle, moved, { recursive: true })
    const movedReport = await verifyCorpus(join(moved, 'merged'))
    assert.deepEqual(movedReport.failures, [])

    const views = join(bundle, 'merged-views')
    const exported = await exportCorpusViews(merged, views, 'all')
    assert.ok(exported.views > 0)
    const provenance = JSON.parse(
      readFileSync(join(views, 'restricted-provenance.json'), 'utf8'),
    ) as { views: number; deals: unknown[] }
    assert.equal(provenance.views, exported.views)
    assert.ok(provenance.deals.length > 0)
    const portable = join(work, 'kaggle bundle')
    cpSync(views, portable, { recursive: true })
    rmSync(bundle, { recursive: true, force: true })
    const viewReport = await validateViewDirectory(portable, {
      requireProvenance: true,
    })
    assert.deepEqual(viewReport.failures, [])

    const rebuilt = join(work, 'rebuild')
    mkdirSync(rebuilt, { recursive: true })
    const a = join(rebuilt, 'pc1')
    const b = join(rebuilt, 'pc2')
    await runCorpus({
      masterSeed: TEST_SEED,
      config: production('gate-pc1', {}, 2),
      outDir: a,
      workers: 1,
    })
    await runCorpus({
      masterSeed: TEST_SEED,
      config: production('gate-pc2', {}, 2),
      outDir: b,
      workers: 1,
    })
    const mergedAgain = join(rebuilt, 'merged')
    await mergeCorpora([a, b], mergedAgain)
    const shard = join(
      a,
      'blocks/block-00000/restricted/games/part-00000.jsonl.gz',
    )
    writeFileSync(shard, 'corrupt')
    await assert.rejects(() =>
      exportCorpusViews(mergedAgain, join(rebuilt, 'views'), 'all'),
    )
    assert.equal(existsSync(join(rebuilt, 'views', 'manifest.json')), false)
  })

  it('validates merged views and leaves no completed manifest after failure', async () => {
    const first = await generate('view-a', 'gate-view-a', {}, 1)
    const second = await generate('view-b', 'gate-view-b', {}, 1)
    const viewsA = join(work, 'views-a')
    const viewsB = join(work, 'views-b')
    await exportCorpusViews(first.outDir, viewsA, 'all')
    await exportCorpusViews(second.outDir, viewsB, 'all')
    const merged = join(work, 'views-merged')
    const combined = await mergeViews([viewsA, viewsB], merged)
    assert.ok(combined.views > 0)
    const nestedA = join(work, 'views-nested-a')
    const nestedB = join(work, 'views-nested-b')
    mkdirSync(nestedA, { recursive: true })
    mkdirSync(nestedB, { recursive: true })
    cpSync(viewsA, join(nestedA, 'inner'), { recursive: true })
    cpSync(viewsB, join(nestedB, 'inner'), { recursive: true })
    const viewsACount = JSON.parse(
      readFileSync(join(viewsA, 'manifest.json'), 'utf8'),
    ) as { views: number }
    const viewsBCount = JSON.parse(
      readFileSync(join(viewsB, 'manifest.json'), 'utf8'),
    ) as { views: number }
    writeFileSync(
      join(nestedA, 'manifest.json'),
      `${JSON.stringify(
        {
          schemaVersion: 'literature-training-view/3',
          datasetSchema: 'literature-dataset/2',
          views: viewsACount.views,
          blocks: [{ name: 'inner', views: viewsACount.views }],
        },
        null,
        2,
      )}\n`,
    )
    writeFileSync(
      join(nestedB, 'manifest.json'),
      `${JSON.stringify(
        {
          schemaVersion: 'literature-training-view/3',
          datasetSchema: 'literature-dataset/2',
          views: viewsBCount.views,
          blocks: [{ name: 'inner', views: viewsBCount.views }],
        },
        null,
        2,
      )}\n`,
    )
    const provenanceA = JSON.parse(
      readFileSync(join(viewsA, 'restricted-provenance.json'), 'utf8'),
    ) as Record<string, unknown>
    const provenanceB = JSON.parse(
      readFileSync(join(viewsB, 'restricted-provenance.json'), 'utf8'),
    ) as Record<string, unknown>
    delete provenanceA.integritySha256
    delete provenanceB.integritySha256
    writeFileSync(
      join(nestedA, 'restricted-provenance.json'),
      `${JSON.stringify(bindProvenanceIntegrity(nestedA, provenanceA as never), null, 2)}\n`,
    )
    writeFileSync(
      join(nestedB, 'restricted-provenance.json'),
      `${JSON.stringify(bindProvenanceIntegrity(nestedB, provenanceB as never), null, 2)}\n`,
    )
    const nestedMerged = await mergeViews(
      [nestedA, nestedB],
      join(work, 'views-nested-merged'),
    )
    assert.equal(nestedMerged.views, combined.views)

    const broken = join(work, 'views-broken')
    cpSync(viewsB, broken, { recursive: true })
    const shard = readdirSync(join(broken, 'block-00000')).find((name) =>
      name.endsWith('.gz'),
    )
    writeFileSync(join(broken, 'block-00000', shard ?? 'missing'), 'nope')
    const failed = join(work, 'views-failed')
    await assert.rejects(() => mergeViews([viewsA, broken], failed))
    assert.equal(existsSync(join(failed, 'manifest.json')), false)

    await assert.rejects(() =>
      mergeViews([viewsA, viewsA], join(work, 'views-dup')),
    )
    await assert.rejects(() =>
      mergeCorpora([first.outDir, first.outDir], join(work, 'dup-corpus')),
    )
  })

  it('reuses verified blocks and still rejects later corruption', async () => {
    const corpus = await generate('replay-cache', 'gate-cache', {}, 2)
    resetDatasetReplayPasses()
    const first = await verifyCorpus(corpus.outDir)
    assert.deepEqual(first.failures, [])
    const passes = countDatasetReplayPasses()
    const second = await verifyCorpus(corpus.outDir)
    assert.deepEqual(second.failures, [])
    assert.equal(countDatasetReplayPasses(), passes)
    writeFileSync(
      join(
        corpus.outDir,
        'blocks/block-00000/restricted/games/part-00000.jsonl.gz',
      ),
      'corrupt',
    )
    const corrupted = await verifyCorpus(corpus.outDir)
    assert.ok(corrupted.failures.length > 0)
  })

  it('lets only one generator write a corpus directory', async () => {
    const outDir = join(work, 'concurrent')
    const cli = join(process.cwd(), 'src/cli.ts')
    const args = [
      '--experimental-strip-types',
      cli,
      'corpus',
      '--out',
      outDir,
      '--games',
      '1',
      '--block-size',
      '1',
      '--workers',
      '1',
      '--corpus',
      'gate-concurrent',
      '--seed',
      TEST_SEED,
      '--config',
      join(work, 'plain.json'),
    ]
    writeFileSync(
      join(work, 'plain.json'),
      `${JSON.stringify({ ...PLAIN, shards: 1 }, null, 2)}\n`,
    )
    const run = () =>
      new Promise<number>((resolve) => {
        const child = spawn(process.execPath, args, {
          cwd: process.cwd(),
          stdio: 'ignore',
        })
        child.on('exit', (code) => resolve(code ?? 1))
      })
    const [left, right] = await Promise.all([run(), run()])
    assert.equal([left, right].filter((code) => code === 0).length, 1)
    const report = await verifyCorpus(outDir)
    assert.deepEqual(report.failures, [])
  })
})
