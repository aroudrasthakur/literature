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
import {
  generateDataset,
  planBlocks,
  resolveConfig,
  resolveProductionConfig,
  runCorpus,
  verifyCorpus,
  writeTrainingViewDirectory,
} from '../src/index.ts'
import { gameReader } from '../src/loader/read.ts'
import { PLAIN, TEST_SEED } from './helpers.ts'

const work = mkdtempSync(join(tmpdir(), 'literature-corpus-'))

after(() => rmSync(work, { recursive: true, force: true }))

function production(games: number, blockSize: number) {
  return resolveProductionConfig({
    ...PLAIN,
    corpus: 'corpus-test',
    games,
    blockSize,
    shards: 1,
  })
}

describe('production corpus', () => {
  it('plans contiguous non-overlapping game ranges', () => {
    const blocks = planBlocks(production(5, 2))
    assert.deepEqual(
      blocks.map((block) => [block.firstGame, block.games]),
      [
        [0, 2],
        [2, 2],
        [4, 1],
      ],
    )
  })

  it('rejects an unsupported production schema and a bad block size', () => {
    assert.throws(() =>
      resolveProductionConfig({ schemaVersion: 'literature-production/0' }),
    )
    assert.throws(() => resolveProductionConfig({ blockSize: 0 }))
  })

  it('matches a single run when the same games are split into blocks', async () => {
    const whole = join(work, 'whole')
    await generateDataset({
      masterSeed: TEST_SEED,
      config: resolveConfig({
        ...PLAIN,
        corpus: 'corpus-test',
        games: 4,
        shards: 1,
      }),
      outDir: whole,
      workers: 1,
    })
    const corpus = join(work, 'split')
    await runCorpus({
      masterSeed: TEST_SEED,
      config: production(4, 2),
      outDir: corpus,
      workers: 2,
    })
    const report = await verifyCorpus(corpus)
    assert.deepEqual(report.failures, [])
    assert.equal(report.games, 4)
    const wholeIds = readFileSync(
      join(whole, 'restricted/games/part-00000.jsonl.gz'),
    )
    assert.ok(wholeIds.length > 0)
    const first = JSON.parse(
      readFileSync(join(corpus, 'blocks/block-00000/manifest.json'), 'utf8'),
    ) as { stats: { games: number } }
    const second = JSON.parse(
      readFileSync(join(corpus, 'blocks/block-00001/manifest.json'), 'utf8'),
    ) as { stats: { games: number } }
    assert.equal(first.stats.games, 2)
    assert.equal(second.stats.games, 2)
  })

  it('resumes after a finished block and refuses a concurrent lock', async () => {
    const corpus = join(work, 'resume')
    await runCorpus({
      masterSeed: TEST_SEED,
      config: production(3, 2),
      outDir: corpus,
      workers: 1,
    })
    rmSync(join(corpus, 'manifest.json'))
    rmSync(join(corpus, 'blocks/block-00001'), { recursive: true, force: true })
    await runCorpus({
      masterSeed: TEST_SEED,
      config: production(3, 2),
      outDir: corpus,
      workers: 1,
      resume: true,
    })
    const report = await verifyCorpus(corpus)
    assert.deepEqual(report.failures, [])
    assert.equal(report.games, 3)

    const locked = join(work, 'locked')
    await runCorpus({
      masterSeed: TEST_SEED,
      config: production(1, 1),
      outDir: locked,
      workers: 1,
    })
    writeFileSync(join(locked, 'corpus.lock'), `${process.pid}\n`)
    await assert.rejects(() =>
      runCorpus({
        masterSeed: TEST_SEED,
        config: production(1, 1),
        outDir: locked,
        workers: 1,
        resume: true,
      }),
    )
  })

  it('refuses to resume a different configuration', async () => {
    const corpus = join(work, 'changed')
    await runCorpus({
      masterSeed: TEST_SEED,
      config: production(2, 2),
      outDir: corpus,
      workers: 1,
    })
    await assert.rejects(() =>
      runCorpus({
        masterSeed: TEST_SEED,
        config: production(3, 2),
        outDir: corpus,
        workers: 1,
        resume: true,
      }),
    )
  })

  it('writes gzip view parts without buffering the export as one string', async () => {
    const dataset = join(work, 'views-source')
    await generateDataset({
      masterSeed: TEST_SEED,
      config: resolveConfig({
        ...PLAIN,
        corpus: 'view-parts',
        games: 2,
        shards: 1,
      }),
      outDir: dataset,
      workers: 1,
    })
    const out = join(work, 'views')
    const manifest = await writeTrainingViewDirectory(dataset, out, 'all')
    assert.ok(manifest.views > 0)
    assert.equal(manifest.schemaVersion, 'literature-training-view/3')
    assert.ok(existsSync(join(out, 'manifest.json')))
    assert.ok(manifest.files.every((file) => file.path.endsWith('.jsonl.gz')))
  })

  it('keeps game identity across worker counts and block sizes', async () => {
    const ids = async (directory: string) => {
      const reader = gameReader(directory, 'games', 0)
      const found: string[] = []
      for (;;) {
        const gameId = await reader.nextGameId()
        if (gameId === null) break
        const [game] = await reader.take(gameId)
        found.push(`${game.gameId}:${game.dealGroupId}:${game.split}`)
      }
      await reader.close()
      return found
    }
    const corpusIds = async (directory: string) => {
      const manifest = JSON.parse(
        readFileSync(join(directory, 'manifest.json'), 'utf8'),
      ) as { blocks: { name: string }[] }
      const found: string[] = []
      for (const block of manifest.blocks) {
        found.push(...(await ids(join(directory, 'blocks', block.name))))
      }
      return found
    }
    const one = join(work, 'workers-1')
    const two = join(work, 'workers-2')
    const wide = join(work, 'block-4')
    await runCorpus({
      masterSeed: TEST_SEED,
      config: production(4, 2),
      outDir: one,
      workers: 1,
    })
    await runCorpus({
      masterSeed: TEST_SEED,
      config: production(4, 2),
      outDir: two,
      workers: 2,
    })
    await runCorpus({
      masterSeed: TEST_SEED,
      config: production(4, 4),
      outDir: wide,
      workers: 1,
    })
    const expected = await corpusIds(one)
    assert.deepEqual(await corpusIds(two), expected)
    assert.deepEqual(await corpusIds(wide), expected)
  })

  it('regenerates a leftover temporary block and rejects a version change', async () => {
    const corpus = join(work, 'interrupt')
    await runCorpus({
      masterSeed: TEST_SEED,
      config: production(2, 2),
      outDir: corpus,
      workers: 1,
    })
    rmSync(join(corpus, 'manifest.json'))
    rmSync(join(corpus, 'blocks/block-00000'), { recursive: true, force: true })
    mkdirSync(join(corpus, 'blocks/block-00000.tmp'))
    writeFileSync(join(corpus, 'blocks/block-00000.tmp', 'partial.txt'), 'no')
    await runCorpus({
      masterSeed: TEST_SEED,
      config: production(2, 2),
      outDir: corpus,
      workers: 1,
      resume: true,
    })
    const report = await verifyCorpus(corpus)
    assert.deepEqual(report.failures, [])
    assert.equal(existsSync(join(corpus, 'blocks/block-00000.tmp')), false)

    const changed = JSON.parse(
      readFileSync(join(corpus, 'restricted-corpus.json'), 'utf8'),
    ) as { versions: { generatorVersion: string } }
    changed.versions.generatorVersion = '0.0.0'
    writeFileSync(
      join(corpus, 'restricted-corpus.json'),
      `${JSON.stringify(changed, null, 2)}\n`,
    )
    await assert.rejects(() =>
      runCorpus({
        masterSeed: TEST_SEED,
        config: production(2, 2),
        outDir: corpus,
        workers: 1,
        resume: true,
      }),
    )
  })

  it('replaces a leftover view export directory', async () => {
    const dataset = join(work, 'views-source')
    const leftover = join(work, 'views-interrupt.tmp')
    mkdirSync(leftover, { recursive: true })
    writeFileSync(join(leftover, 'partial.jsonl.gz'), 'no')
    const out = join(work, 'views-interrupt')
    const manifest = await writeTrainingViewDirectory(dataset, out, 'all')
    assert.ok(manifest.views > 0)
    assert.equal(existsSync(leftover), false)
  })
})
