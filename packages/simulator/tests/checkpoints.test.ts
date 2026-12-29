import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import {
  cpSync,
  existsSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { after, describe, it } from 'node:test'
import { gunzipSync, gzipSync } from 'node:zlib'
import {
  checkpointCounts,
  COMPATIBLE_GENERATOR_SOURCE_HASHES,
  countDatasetReplayPasses,
  exportCorpusViews,
  forgetVerifiedBlocks,
  loadTrainingViews,
  mergeCorpora,
  productionDealConflicts,
  resetDatasetReplayPasses,
  resolveProductionConfig,
  runCorpus,
  enableCheckpoints,
  validateViewDirectory,
  verifyCorpus,
} from '../src/index.ts'
import { loadTrainingSelection } from '../src/loader/training.ts'
import { PLAIN, TEST_SEED } from './helpers.ts'

const work = mkdtempSync(join(tmpdir(), 'literature-checkpoints-'))
after(() => {
  enableCheckpoints(null)
  rmSync(work, { recursive: true, force: true })
})

function readJson(path: string) {
  return JSON.parse(readFileSync(path, 'utf8'))
}

function writeJson(path: string, value: unknown): void {
  writeFileSync(path, `${JSON.stringify(value, null, 2)}\n`)
}

function sha256(path: string): string {
  return createHash('sha256').update(readFileSync(path)).digest('hex')
}

async function generate(name: string, hash: string): Promise<string> {
  const outDir = join(work, name)
  await runCorpus({
    masterSeed: TEST_SEED,
    config: resolveProductionConfig({
      ...PLAIN,
      corpus: name,
      games: 2,
      blockSize: 1,
      shards: 1,
    }),
    outDir,
    workers: 1,
  })
  const manifest = readJson(join(outDir, 'manifest.json'))
  for (const block of manifest.blocks) {
    const path = join(outDir, 'blocks', block.name, 'manifest.json')
    const inner = readJson(path)
    inner.versions.generatorSourceHash = hash
    writeJson(path, inner)
    block.manifestSha256 = sha256(path)
  }
  manifest.versions.generatorSourceHash = hash
  writeJson(join(outDir, 'manifest.json'), manifest)
  const restricted = readJson(join(outDir, 'restricted-corpus.json'))
  restricted.versions.generatorSourceHash = hash
  writeJson(join(outDir, 'restricted-corpus.json'), restricted)
  return outDir
}

function restart(checkpoints: string): void {
  forgetVerifiedBlocks()
  resetDatasetReplayPasses()
  enableCheckpoints(checkpoints)
}

describe('persistent block checkpoints', () => {
  it('reuses verified and exported blocks across processes', async () => {
    const [leftHash, rightHash] = COMPATIBLE_GENERATOR_SOURCE_HASHES
    const left = await generate('left', leftHash)
    const right = await generate('right', rightHash)
    const checkpoints = join(work, 'checkpoints')

    const block = join(left, 'blocks', 'block-00000')
    for (const split of ['train', 'validation', 'test'] as const) {
      const full: string[] = []
      for await (const view of loadTrainingViews(block, { split })) {
        full.push(view.decisionId)
      }
      const selected: string[] = []
      for await (const entry of loadTrainingSelection(block, { split })) {
        selected.push(entry.decisionId)
      }
      assert.deepEqual(selected, full)
    }

    restart(checkpoints)
    const merged = join(work, 'merged')
    await assert.rejects(
      mergeCorpora([left, right], merged, 2, {
        hooks: {
          beforePublish: () => {
            throw new Error('interrupted')
          },
        },
      }),
      /interrupted/,
    )
    assert.equal(existsSync(merged), false)
    assert.equal(countDatasetReplayPasses(), 4)

    restart(checkpoints)
    const manifest = await mergeCorpora([left, right], merged, 2)
    assert.equal(countDatasetReplayPasses(), 0)
    assert.equal(checkpointCounts().reused, 4)
    assert.equal(manifest.games, 4)

    restart(checkpoints)
    const verified = await verifyCorpus(merged, 2)
    assert.deepEqual(verified.failures, [])
    assert.equal(countDatasetReplayPasses(), 0)
    assert.ok(
      productionDealConflicts([
        verified.deals[0],
        {
          ...verified.deals[0],
          gameId: 'other',
          split: verified.deals[0].split === 'test' ? 'train' : 'test',
        },
      ]).length > 0,
    )

    const views = join(work, 'views')
    await assert.rejects(
      exportCorpusViews(
        merged,
        views,
        'all',
        {
          beforePublish: () => {
            throw new Error('interrupted export')
          },
        },
        2,
      ),
      /interrupted export/,
    )
    assert.equal(existsSync(views), false)
    assert.equal(checkpointCounts().exported, 4)

    restart(checkpoints)
    const exported = await exportCorpusViews(merged, views, 'all', {}, 2)
    assert.equal(countDatasetReplayPasses(), 0)
    assert.equal(checkpointCounts().exportReused, 4)
    assert.equal(checkpointCounts().exported, 0)
    const report = await validateViewDirectory(views, {
      requireProvenance: true,
      nestedProvenance: true,
    })
    assert.deepEqual(report.failures, [])
    assert.equal(report.records, exported.views)
    assert.equal(
      readJson(join(views, 'source-00000', 'restricted-provenance.json'))
        .versions.generatorSourceHash,
      leftHash,
    )
    assert.equal(
      readJson(join(views, 'source-00001', 'restricted-provenance.json'))
        .versions.generatorSourceHash,
      rightHash,
    )

    enableCheckpoints(null)
    const plain = join(work, 'plain-views')
    await exportCorpusViews(merged, plain, 'all')
    assert.equal(
      sha256(join(plain, 'restricted-provenance.json')),
      sha256(join(views, 'restricted-provenance.json')),
    )

    const moved = join(work, 'moved-views')
    cpSync(views, moved, { recursive: true })
    assert.deepEqual(
      (await validateViewDirectory(moved, { requireProvenance: true }))
        .failures,
      [],
    )

    restart(checkpoints)
    await assert.rejects(
      exportCorpusViews(
        merged,
        join(work, 'duplicate-views'),
        'all',
        {
          afterExportWrite: (temporary) => {
            const leaf = join(temporary, 'source-00000', 'block-00000')
            const part = join(leaf, 'part-00000.jsonl.gz')
            const text = gunzipSync(readFileSync(part)).toString('utf8')
            const doubled = text + text.split('\n')[0] + '\n'
            writeFileSync(part, gzipSync(doubled))
            const leafManifest = readJson(join(leaf, 'manifest.json'))
            leafManifest.files[0].rows += 1
            leafManifest.views += 1
            leafManifest.files[0].contentSha256 = createHash('sha256')
              .update(doubled)
              .digest('hex')
            writeJson(join(leaf, 'manifest.json'), leafManifest)
          },
        },
        2,
      ),
      /duplicate decision/,
    )
    assert.equal(existsSync(join(work, 'duplicate-views')), false)

    const exportDir = join(checkpoints, 'export')
    const damaged = join(exportDir, readdirSync(exportDir)[0], 'views')
    writeFileSync(join(damaged, 'part-00000.jsonl.gz'), 'damaged')
    const verifyDir = join(checkpoints, 'verify')
    const [first, second] = readdirSync(verifyDir)
    const stale = readJson(join(verifyDir, first))
    stale.key = '0'.repeat(64)
    writeJson(join(verifyDir, first), stale)
    writeFileSync(join(verifyDir, second), '{')
    restart(checkpoints)
    await exportCorpusViews(merged, join(work, 'again-views'), 'all', {}, 2)
    assert.equal(countDatasetReplayPasses(), 2)
    assert.equal(checkpointCounts().exported, 1)
    assert.equal(checkpointCounts().exportReused, 3)

    const shard = join(
      left,
      'blocks',
      'block-00000',
      'restricted',
      'games',
      'part-00000.jsonl.gz',
    )
    const original = readFileSync(shard)
    writeFileSync(shard, gzipSync(''))
    restart(checkpoints)
    const broken = await verifyCorpus(left, 2)
    assert.ok(broken.failures.length > 0)
    assert.equal(countDatasetReplayPasses(), 1)
    writeFileSync(shard, original)
    restart(checkpoints)
    assert.deepEqual((await verifyCorpus(left, 2)).failures, [])
    assert.equal(countDatasetReplayPasses(), 0)
    enableCheckpoints(null)
  })
})
