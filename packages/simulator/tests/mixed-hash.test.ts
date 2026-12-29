import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import {
  cpSync,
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
  COMPATIBLE_GENERATOR_SOURCE_HASHES,
  collectVersions,
  compatibleRecordedVersions,
  exportCorpusViews,
  mergeCorpora,
  mergeViews,
  recordedVersionsCompatible,
  resolveProductionConfig,
  resumeVersionsMatch,
  runCorpus,
  validateViewDirectory,
  verifyCorpus,
} from '../src/index.ts'
import { PLAIN, TEST_SEED } from './helpers.ts'

const work = mkdtempSync(join(tmpdir(), 'literature-mixed-hash-'))
const ORIGINAL_HASH = COMPATIBLE_GENERATOR_SOURCE_HASHES[0]
const EXTRA_HASH = COMPATIBLE_GENERATOR_SOURCE_HASHES[1]

after(() => rmSync(work, { recursive: true, force: true }))

function production(corpus: string) {
  return resolveProductionConfig({
    ...PLAIN,
    corpus,
    games: 1,
    blockSize: 1,
    shards: 1,
  })
}

async function generate(name: string, corpus: string) {
  const outDir = join(work, name)
  const manifest = await runCorpus({
    masterSeed: TEST_SEED,
    config: production(corpus),
    outDir,
    workers: 1,
  })
  return { outDir, manifest }
}

function writeJson(path: string, value: unknown): void {
  writeFileSync(path, `${JSON.stringify(value, null, 2)}\n`)
}

function fileSha256(path: string): string {
  return createHash('sha256').update(readFileSync(path)).digest('hex')
}

function rewriteGeneratorHash(directory: string, hash: string): void {
  const manifestPath = join(directory, 'manifest.json')
  const manifest = JSON.parse(readFileSync(manifestPath, 'utf8')) as {
    versions: { generatorSourceHash: string }
    blocks: { name: string; manifestSha256: string }[]
  }
  for (const block of manifest.blocks) {
    const blockManifestPath = join(
      directory,
      'blocks',
      block.name,
      'manifest.json',
    )
    const blockManifest = JSON.parse(
      readFileSync(blockManifestPath, 'utf8'),
    ) as { versions: { generatorSourceHash: string } }
    blockManifest.versions.generatorSourceHash = hash
    writeJson(blockManifestPath, blockManifest)
    block.manifestSha256 = fileSha256(blockManifestPath)
  }
  manifest.versions.generatorSourceHash = hash
  writeJson(manifestPath, manifest)
  const restrictedPath = join(directory, 'restricted-corpus.json')
  const restricted = JSON.parse(readFileSync(restrictedPath, 'utf8')) as {
    versions: { generatorSourceHash: string }
  }
  restricted.versions.generatorSourceHash = hash
  writeJson(restrictedPath, restricted)
}

function rewriteEngineHash(directory: string, hash: string): void {
  const manifestPath = join(directory, 'manifest.json')
  const manifest = JSON.parse(readFileSync(manifestPath, 'utf8')) as {
    versions: { engineSourceHash: string }
    blocks: { name: string; manifestSha256: string }[]
  }
  for (const block of manifest.blocks) {
    const blockManifestPath = join(
      directory,
      'blocks',
      block.name,
      'manifest.json',
    )
    const blockManifest = JSON.parse(
      readFileSync(blockManifestPath, 'utf8'),
    ) as { versions: { engineSourceHash: string } }
    blockManifest.versions.engineSourceHash = hash
    writeJson(blockManifestPath, blockManifest)
    block.manifestSha256 = fileSha256(blockManifestPath)
  }
  manifest.versions.engineSourceHash = hash
  writeJson(manifestPath, manifest)
  const restrictedPath = join(directory, 'restricted-corpus.json')
  const restricted = JSON.parse(readFileSync(restrictedPath, 'utf8')) as {
    versions: { engineSourceHash: string }
  }
  restricted.versions.engineSourceHash = hash
  writeJson(restrictedPath, restricted)
}

function recordedHash(directory: string): string {
  const manifest = JSON.parse(
    readFileSync(join(directory, 'manifest.json'), 'utf8'),
  ) as { versions: { generatorSourceHash: string } }
  return manifest.versions.generatorSourceHash
}

function provenanceHash(directory: string): string {
  const provenance = JSON.parse(
    readFileSync(join(directory, 'restricted-provenance.json'), 'utf8'),
  ) as { versions: { generatorSourceHash: string } }
  return provenance.versions.generatorSourceHash
}

describe('mixed compatible generator hashes', () => {
  it('treats the two documented hashes as compatible and rejects unknown hashes', () => {
    const current = collectVersions()
    const original = { ...current, generatorSourceHash: ORIGINAL_HASH }
    const extra = { ...current, generatorSourceHash: EXTRA_HASH }
    assert.equal(recordedVersionsCompatible(original), true)
    assert.equal(recordedVersionsCompatible(extra), true)
    assert.equal(compatibleRecordedVersions(original, extra), true)
    assert.equal(
      recordedVersionsCompatible({
        ...current,
        generatorSourceHash: '0'.repeat(64),
      }),
      false,
    )
    assert.equal(
      compatibleRecordedVersions(original, {
        ...current,
        generatorSourceHash: '0'.repeat(64),
      }),
      false,
    )
    assert.equal(
      compatibleRecordedVersions(original, {
        ...current,
        engineSourceHash: '1'.repeat(64),
        generatorSourceHash: EXTRA_HASH,
      }),
      false,
    )
    assert.equal(resumeVersionsMatch(current), true)
    if (current.generatorSourceHash !== ORIGINAL_HASH) {
      assert.equal(resumeVersionsMatch(original), false)
    }
    if (current.generatorSourceHash !== EXTRA_HASH) {
      assert.equal(resumeVersionsMatch(extra), false)
    }
  })

  it('merges, verifies and exports corpora that keep distinct approved hashes', async () => {
    const first = await generate('mix-a', 'mix-a')
    const second = await generate('mix-b', 'mix-b')
    rewriteGeneratorHash(first.outDir, ORIGINAL_HASH)
    rewriteGeneratorHash(second.outDir, EXTRA_HASH)
    assert.equal(recordedHash(first.outDir), ORIGINAL_HASH)
    assert.equal(recordedHash(second.outDir), EXTRA_HASH)
    assert.deepEqual((await verifyCorpus(first.outDir)).failures, [])
    assert.deepEqual((await verifyCorpus(second.outDir)).failures, [])

    const merged = join(work, 'mix-merged')
    const manifest = await mergeCorpora([first.outDir, second.outDir], merged)
    assert.equal(manifest.games, 2)
    assert.equal(recordedHash(first.outDir), ORIGINAL_HASH)
    assert.equal(recordedHash(second.outDir), EXTRA_HASH)
    assert.deepEqual((await verifyCorpus(merged)).failures, [])

    const views = join(work, 'mix-views')
    const exported = await exportCorpusViews(merged, views, 'all')
    assert.ok(exported.views > 0)
    assert.deepEqual((await validateViewDirectory(views)).failures, [])
    const nested = readdirSync(views)
      .filter((name) => name.startsWith('source-'))
      .sort()
    assert.equal(nested.length, 2)
    const nestedHashes = nested
      .map((name) => provenanceHash(join(views, name)))
      .sort()
    assert.deepEqual(nestedHashes, [ORIGINAL_HASH, EXTRA_HASH].sort())

    const firstViews = join(work, 'mix-views-a')
    const secondViews = join(work, 'mix-views-b')
    await exportCorpusViews(first.outDir, firstViews, 'all')
    await exportCorpusViews(second.outDir, secondViews, 'all')
    assert.equal(provenanceHash(firstViews), ORIGINAL_HASH)
    assert.equal(provenanceHash(secondViews), EXTRA_HASH)
    const combined = join(work, 'mix-combined-views')
    await mergeViews([firstViews, secondViews], combined)
    assert.equal(provenanceHash(firstViews), ORIGINAL_HASH)
    assert.equal(provenanceHash(secondViews), EXTRA_HASH)
    assert.deepEqual((await validateViewDirectory(combined)).failures, [])
  })

  it('rejects unknown hashes and incompatible engines before replay', async () => {
    const unknownA = await generate('mix-unknown-a', 'mix-unknown-a')
    const unknownB = await generate('mix-unknown-b', 'mix-unknown-b')
    rewriteGeneratorHash(unknownA.outDir, '0'.repeat(64))
    rewriteGeneratorHash(unknownB.outDir, '0'.repeat(64))
    rmSync(join(unknownA.outDir, 'blocks', 'block-00000'), {
      recursive: true,
      force: true,
    })
    await assert.rejects(
      () =>
        mergeCorpora(
          [unknownA.outDir, unknownB.outDir],
          join(work, 'mix-unknown-merge'),
        ),
      /version differs/,
    )

    const engineA = await generate('mix-engine-a', 'mix-engine-a')
    const engineB = await generate('mix-engine-b', 'mix-engine-b')
    rewriteGeneratorHash(engineA.outDir, ORIGINAL_HASH)
    rewriteEngineHash(engineB.outDir, '1'.repeat(64))
    await assert.rejects(
      () =>
        mergeCorpora(
          [engineA.outDir, engineB.outDir],
          join(work, 'mix-engine-merge'),
        ),
      /version differs|incompatible/,
    )
  })

  it('keeps resume strict for a documented compatible hash', async () => {
    const corpus = await generate('mix-resume', 'mix-resume')
    const current = collectVersions()
    const historical =
      current.generatorSourceHash === ORIGINAL_HASH ? EXTRA_HASH : ORIGINAL_HASH
    rewriteGeneratorHash(corpus.outDir, historical)
    const resumeDir = join(work, 'mix-resume-copy')
    cpSync(corpus.outDir, resumeDir, { recursive: true })
    await assert.rejects(
      () =>
        runCorpus({
          masterSeed: TEST_SEED,
          config: production('mix-resume'),
          outDir: resumeDir,
          workers: 1,
          resume: true,
        }),
      /generator, engine, memory or ruleset version differs/,
    )
    assert.equal(recordedHash(resumeDir), historical)
  })
})
