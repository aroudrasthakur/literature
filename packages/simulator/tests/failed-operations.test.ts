import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import {
  cpSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  renameSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { after, before, describe, it } from 'node:test'
import { gunzipSync } from 'node:zlib'
import {
  exportCorpusViews,
  mergeCorpora,
  mergeViews,
  resolveProductionConfig,
  runCorpus,
  validateViewDirectory,
  verifyCorpus,
  writeTrainingViewDirectory,
} from '../src/index.ts'
import { publishDirectory } from '../src/runner/output.ts'
import { PLAIN, TEST_SEED } from './helpers.ts'

const work = mkdtempSync(join(tmpdir(), 'literature-failed-'))
const bundle = join(work, 'bundle')
const pc1 = join(bundle, 'pc1')
const pc2 = join(bundle, 'pc2')
const views1 = join(bundle, 'views1')
const views2 = join(bundle, 'views2')

function options(corpus: string, outDir: string) {
  return {
    masterSeed: TEST_SEED,
    config: resolveProductionConfig({
      ...PLAIN,
      corpus,
      games: 2,
      blockSize: 1,
      shards: 1,
    }),
    outDir,
    workers: 1,
  }
}

function filesOf(directory: string): string[] {
  return readdirSync(directory, { recursive: true, withFileTypes: true })
    .filter((entry) => entry.isFile())
    .map((entry) => join(entry.parentPath, entry.name))
    .sort()
}

/** Every file name and its content. */
function snapshot(directory: string): string[] {
  return filesOf(directory).map(
    (path) =>
      `${path} ${createHash('sha256').update(readFileSync(path)).digest('hex')}`,
  )
}

/** The operation must fail and leave every file in the folder as it was. */
async function leavesUntouched(
  directory: string,
  operation: () => Promise<unknown>,
  message: RegExp,
): Promise<void> {
  const earlier = snapshot(directory)
  assert.ok(earlier.length > 0)
  await assert.rejects(operation, message)
  assert.deepEqual(snapshot(directory), earlier)
}

function rewriteJson(
  path: string,
  change: (value: Record<string, unknown>) => void,
): void {
  const value = JSON.parse(readFileSync(path, 'utf8')) as Record<
    string,
    unknown
  >
  change(value)
  writeFileSync(path, `${JSON.stringify(value, null, 2)}\n`)
}

before(async () => {
  mkdirSync(bundle)
  await runCorpus(options('failed-pc1', pc1))
  await runCorpus(options('failed-pc2', pc2))
  await exportCorpusViews(pc1, views1)
  await exportCorpusViews(pc2, views2)
})

after(() => rmSync(work, { recursive: true, force: true }))

describe('failed dataset operations', () => {
  it('keep a dataset named as the output', async () => {
    await leavesUntouched(
      bundle,
      () => mergeCorpora([pc1, pc2], pc1),
      /inside a source/,
    )
    await leavesUntouched(
      bundle,
      () => mergeCorpora([pc1, pc2], views1),
      /not empty/,
    )
    await leavesUntouched(
      bundle,
      () => mergeViews([views1, views2], pc1),
      /not empty/,
    )
    await leavesUntouched(
      bundle,
      () => exportCorpusViews(pc1, pc2),
      /not empty/,
    )
  })

  it('keep a dataset that has the temporary name of the output', async () => {
    const corpusOut = join(work, 'corpus-out')
    const viewsOut = join(work, 'views-out')
    cpSync(pc1, `${corpusOut}.tmp`, { recursive: true })
    cpSync(views1, `${viewsOut}.tmp`, { recursive: true })
    const leftoverCorpus = snapshot(`${corpusOut}.tmp`)
    const leftoverViews = snapshot(`${viewsOut}.tmp`)
    await mergeCorpora([pc1, pc2], corpusOut)
    await mergeViews([views1, views2], viewsOut)
    await exportCorpusViews(pc1, join(work, 'views-from-pc1'))
    assert.deepEqual(snapshot(`${corpusOut}.tmp`), leftoverCorpus)
    assert.deepEqual(snapshot(`${viewsOut}.tmp`), leftoverViews)
    const held = join(work, 'held-views')
    cpSync(views1, `${held}.tmp`, { recursive: true })
    const leftoverHeld = snapshot(`${held}.tmp`)
    await leavesUntouched(
      work,
      () => writeTrainingViewDirectory(join(pc1, 'blocks/block-00000'), held),
      /may hold a dataset/,
    )
    assert.deepEqual(snapshot(`${held}.tmp`), leftoverHeld)
    rmSync(`${corpusOut}.tmp`, { recursive: true })
    rmSync(`${viewsOut}.tmp`, { recursive: true })
    rmSync(`${held}.tmp`, { recursive: true })
    rmSync(corpusOut, { recursive: true, force: true })
    rmSync(viewsOut, { recursive: true, force: true })
  })

  it('never write inside a source', async () => {
    await leavesUntouched(
      bundle,
      () => exportCorpusViews(pc1, join(pc1, 'blocks/views')),
      /inside a source/,
    )
    await leavesUntouched(
      bundle,
      () => mergeViews([views1, views2], join(views1, 'merged')),
      /inside a source/,
    )
    const merged = join(bundle, 'merged')
    await mergeCorpora([pc1, pc2], merged)
    await leavesUntouched(
      bundle,
      () => exportCorpusViews(merged, join(pc2, 'blocks/views')),
      /inside a source/,
    )
    rmSync(merged, { recursive: true })
  })

  it('refuse to replace an output that was filled during the run', () => {
    const temporary = join(work, 'late.tmp')
    const output = join(work, 'late')
    mkdirSync(temporary)
    mkdirSync(output)
    writeFileSync(join(output, 'manifest.json'), 'kept')
    assert.throws(() => publishDirectory(temporary, output))
    assert.equal(readFileSync(join(output, 'manifest.json'), 'utf8'), 'kept')
    rmSync(join(output, 'manifest.json'))
    publishDirectory(temporary, output)
    assert.equal(existsSync(temporary), false)
  })

  it('keep the manifest and the blocks when a resume fails', async () => {
    const corpus = join(work, 'resumed')
    cpSync(pc1, corpus, { recursive: true })
    const resume = { ...options('failed-pc1', corpus), resume: true }
    const extra = join(corpus, 'blocks/notes')
    mkdirSync(extra)
    writeFileSync(join(extra, 'notes.txt'), 'mine')
    await leavesUntouched(
      corpus,
      () => runCorpus(resume),
      /block count does not match/,
    )
    rmSync(extra, { recursive: true })

    const damaged = join(
      corpus,
      'blocks/block-00001/restricted/games/part-00000.jsonl.gz',
    )
    writeFileSync(damaged, 'corrupt')
    await leavesUntouched(
      corpus,
      () => runCorpus({ ...resume, hooks: { freeBytes: () => 0 } }),
      /free disk/,
    )
    await runCorpus(resume)
    assert.deepEqual((await verifyCorpus(corpus)).failures, [])
    assert.equal(
      readFileSync(join(corpus, 'manifest.json'), 'utf8'),
      readFileSync(join(pc1, 'manifest.json'), 'utf8'),
    )
  })
})

describe('corpora from another version', () => {
  const explained =
    /written by generator 0\.5\.0 .*Use the commit that generated/

  it('are refused with an explanation, and left alone', async () => {
    // Generator 0.5.0 recorded neither a target nor player-action counts.
    const old = join(work, 'old')
    cpSync(pc1, old, { recursive: true })
    const strip = (value: Record<string, unknown>) => {
      delete value.target
      delete value.playerActions
      delete value.overshoot
      ;(value.versions as Record<string, unknown>).generatorVersion = '0.5.0'
    }
    rewriteJson(join(old, 'manifest.json'), strip)
    rewriteJson(join(old, 'restricted-corpus.json'), (value) => {
      strip(value)
      const config = value.config as Record<string, unknown>
      delete config.target
      config.games = 2
    })
    assert.match((await verifyCorpus(old)).failures[0], explained)
    await leavesUntouched(
      old,
      () => exportCorpusViews(old, join(work, 'old-views')),
      explained,
    )
    await leavesUntouched(
      old,
      () => mergeCorpora([old, pc2], join(work, 'old-merge')),
      explained,
    )
    assert.equal(existsSync(join(work, 'old-views')), false)
  })

  it('are refused when only the generator source differs', async () => {
    const other = join(work, 'other-source')
    cpSync(pc1, other, { recursive: true })
    for (const name of ['manifest.json', 'restricted-corpus.json']) {
      rewriteJson(join(other, name), (value) => {
        const versions = value.versions as Record<string, unknown>
        versions.generatorSourceHash = '0'.repeat(64)
      })
    }
    await leavesUntouched(
      other,
      () => exportCorpusViews(other, join(work, 'other-views')),
      /version differs.*source 000000000000.*Use the commit/,
    )
  })
})

describe('merge layout', () => {
  it('is refused when the training loader could not read it', async () => {
    const nested = join(bundle, 'combined/views')
    await leavesUntouched(
      bundle,
      () => mergeViews([views1, views2], nested),
      /beside its sources/,
    )
    await leavesUntouched(
      bundle,
      () => mergeCorpora([pc1, pc2], join(bundle, 'combined/corpus')),
      /beside its sources/,
    )
  })

  it('may be above its sources, and stays valid after a move', async () => {
    const above = join(work, 'above')
    const merged = await mergeViews([views1, views2], join(above, '../joined'))
    assert.ok(merged.views > 0)
    const joined = join(work, 'joined')
    // The reader's own rule, with no wider folder allowed.
    assert.deepEqual((await validateViewDirectory(joined)).failures, [])
    const moved = join(work, 'moved')
    mkdirSync(moved)
    cpSync(bundle, join(moved, 'bundle'), { recursive: true })
    renameSync(joined, join(moved, 'joined'))
    assert.deepEqual(
      (await validateViewDirectory(join(moved, 'joined'))).failures,
      [],
    )
  })
})

describe('restricted deal information', () => {
  it('stays in its own file and out of every exported record', () => {
    const provenance = JSON.parse(
      readFileSync(join(views1, 'restricted-provenance.json'), 'utf8'),
    ) as { deals: { fingerprint: string; relatedDealKey: string }[] }
    const restricted = JSON.parse(
      readFileSync(join(pc1, 'restricted-corpus.json'), 'utf8'),
    ) as { masterSeed: string }
    const seeds = [restricted.masterSeed]
    const hidden = [
      ...seeds,
      ...provenance.deals.flatMap((deal) => [
        deal.fingerprint,
        deal.relatedDealKey,
      ]),
    ]
    assert.ok(provenance.deals.length > 0)
    assert.ok(hidden.every((value) => value.length >= 16))
    for (const path of filesOf(views1)) {
      const bytes = readFileSync(path)
      const text = (path.endsWith('.gz') ? gunzipSync(bytes) : bytes).toString()
      const secrets = path.endsWith('restricted-provenance.json')
        ? seeds
        : [...hidden, 'restricted', 'relatedDealKey', 'fingerprint']
      assert.deepEqual(
        secrets.filter((value) => text.includes(value)),
        [],
        path,
      )
    }
  })
})
