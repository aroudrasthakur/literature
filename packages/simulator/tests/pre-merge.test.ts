import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import {
  cpSync,
  existsSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { after, describe, it } from 'node:test'
import { gunzipSync, gzipSync } from 'node:zlib'
import {
  COMPATIBLE_GENERATOR_SOURCE_HASHES,
  bindProvenanceIntegrity,
  collectVersions,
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

const work = mkdtempSync(join(tmpdir(), 'literature-pre-merge-'))
const OTHER_SEED = `${'0'.repeat(63)}2`

after(() => rmSync(work, { recursive: true, force: true }))

function production(corpus: string, overrides: Record<string, unknown> = {}) {
  return resolveProductionConfig({
    ...PLAIN,
    corpus,
    games: 1,
    blockSize: 1,
    shards: 1,
    ...overrides,
  })
}

async function generate(
  name: string,
  corpus: string,
  overrides: Record<string, unknown> = {},
  seed = TEST_SEED,
) {
  const outDir = join(work, name)
  const manifest = await runCorpus({
    masterSeed: seed,
    config: production(corpus, overrides),
    outDir,
    workers: 1,
  })
  return { outDir, manifest }
}

function fileHashes(directory: string): Record<string, string> {
  const hashes: Record<string, string> = {}
  const visit = (current: string, prefix: string) => {
    for (const name of readdirSync(current)) {
      const path = join(current, name)
      const relative = prefix ? `${prefix}/${name}` : name
      const stats = readdirSync(current, { withFileTypes: true }).find(
        (entry) => entry.name === name,
      )
      if (stats?.isDirectory()) visit(path, relative)
      else {
        hashes[relative] = createHash('sha256')
          .update(readFileSync(path))
          .digest('hex')
      }
    }
  }
  visit(directory, '')
  return hashes
}

function readViews(directory: string): Record<string, unknown>[] {
  const records: Record<string, unknown>[] = []
  const visit = (current: string) => {
    const manifest = JSON.parse(
      readFileSync(join(current, 'manifest.json'), 'utf8'),
    ) as {
      files?: { path: string }[]
      blocks?: { name: string }[]
      sources?: { name: string }[]
    }
    const nested = manifest.blocks ?? manifest.sources
    if (nested && !manifest.files) {
      for (const block of nested) visit(join(current, block.name))
      return
    }
    for (const file of manifest.files ?? []) {
      const path = join(current, file.path)
      const text = path.endsWith('.gz')
        ? gunzipSync(readFileSync(path)).toString('utf8')
        : readFileSync(path, 'utf8')
      for (const line of text.split('\n')) {
        if (line.trim())
          records.push(JSON.parse(line) as Record<string, unknown>)
      }
    }
  }
  visit(directory)
  return records
}

describe('pre-merge integrity', () => {
  it('accepts the documented original generator hash and rejects resume drift', () => {
    const current = collectVersions()
    const historical = {
      ...current,
      generatorSourceHash: COMPATIBLE_GENERATOR_SOURCE_HASHES[0],
    }
    assert.equal(recordedVersionsCompatible(historical), true)
    assert.equal(
      recordedVersionsCompatible({
        ...current,
        generatorSourceHash: COMPATIBLE_GENERATOR_SOURCE_HASHES[1],
      }),
      true,
    )
    assert.equal(
      recordedVersionsCompatible({
        ...current,
        generatorSourceHash: '0'.repeat(64),
      }),
      false,
    )
    assert.equal(resumeVersionsMatch(current), true)
    if (current.generatorSourceHash !== COMPATIBLE_GENERATOR_SOURCE_HASHES[0]) {
      assert.equal(resumeVersionsMatch(historical), false)
    }
  })

  it('keeps an existing merged corpus intact when merge is repeated or fails', async () => {
    const first = await generate('h1-a', 'h1-a')
    const second = await generate('h1-b', 'h1-b')
    const merged = join(work, 'h1-merged')
    await mergeCorpora([first.outDir, second.outDir], merged)
    const manifest = readFileSync(join(merged, 'manifest.json'))
    const hashes = fileHashes(merged)
    await assert.rejects(() =>
      mergeCorpora([first.outDir, second.outDir], merged),
    )
    assert.deepEqual(readFileSync(join(merged, 'manifest.json')), manifest)
    assert.deepEqual(fileHashes(merged), hashes)

    await assert.rejects(() =>
      mergeCorpora([first.outDir, second.outDir], first.outDir),
    )
    assert.equal(existsSync(join(first.outDir, 'manifest.json')), true)

    const nestedDest = join(first.outDir, 'nested-merge')
    await assert.rejects(() =>
      mergeCorpora([first.outDir, second.outDir], nestedDest),
    )
    assert.equal(existsSync(nestedDest), false)

    await assert.rejects(() =>
      mergeCorpora([first.outDir, first.outDir], join(work, 'h1-alias')),
    )

    if (process.platform === 'win32') {
      const alias = join(work, 'h1-a-alias')
      try {
        symlinkSync(first.outDir, alias, 'junction')
        await assert.rejects(() =>
          mergeCorpora([first.outDir, alias], join(work, 'h1-alias-out')),
        )
      } catch {
        // Junction creation can require extra Windows privileges.
      }
    }

    await assert.rejects(() =>
      mergeCorpora(
        [first.outDir, second.outDir],
        join(work, 'h1-before-temp'),
        1,
        {
          hooks: {
            beforeTemp: () => {
              throw new Error('fail before temp')
            },
          },
        },
      ),
    )
    assert.equal(
      existsSync(join(work, 'h1-before-temp', 'manifest.json')),
      false,
    )

    await assert.rejects(() =>
      mergeCorpora(
        [first.outDir, second.outDir],
        join(work, 'h1-after-manifest'),
        1,
        {
          hooks: {
            afterTempManifest: () => {
              throw new Error('fail after temp manifest')
            },
          },
        },
      ),
    )
    assert.equal(
      existsSync(join(work, 'h1-after-manifest', 'manifest.json')),
      false,
    )

    await assert.rejects(() =>
      mergeCorpora(
        [first.outDir, second.outDir],
        join(work, 'h1-before-publish'),
        1,
        {
          hooks: {
            beforePublish: () => {
              throw new Error('fail before publish')
            },
          },
        },
      ),
    )
    assert.equal(
      existsSync(join(work, 'h1-before-publish', 'manifest.json')),
      false,
    )

    const invalid = join(work, 'h1-invalid')
    cpSync(second.outDir, invalid, { recursive: true })
    writeFileSync(join(invalid, 'manifest.json'), '{}\n')
    const sourceHashes = fileHashes(first.outDir)
    await assert.rejects(() =>
      mergeCorpora([first.outDir, invalid], join(work, 'h1-invalid-out')),
    )
    assert.deepEqual(fileHashes(first.outDir), sourceHashes)
    assert.deepEqual(fileHashes(merged), hashes)

    const again = join(work, 'h1-merged-ok')
    const ok = await mergeCorpora([first.outDir, second.outDir], again)
    assert.equal(ok.games, first.manifest.games + second.manifest.games)
  })

  it('rejects incompatible generation settings and accepts execution-only differences', async () => {
    const first = await generate('m1-a', 'm1-a', { shards: 1 })
    const compatible = await generate('m1-b', 'm1-b', {
      shards: 1,
      games: 1,
    })
    const merged = await mergeCorpora(
      [first.outDir, compatible.outDir],
      join(work, 'm1-ok'),
    )
    assert.equal(merged.sources.length, 2)

    const rating = await generate('m1-rating', 'm1-rating', {
      difficulty: { kind: 'fixed', rating: 50 },
    })
    await assert.rejects(
      () =>
        mergeCorpora(
          [first.outDir, rating.outDir],
          join(work, 'm1-rating-out'),
        ),
      /difficulty/,
    )

    const roster = await generate('m1-roster', 'm1-roster', {
      rosterMix: [{ weight: 1, seats: ['heuristic-basic'] }],
    })
    await assert.rejects(
      () =>
        mergeCorpora(
          [first.outDir, roster.outDir],
          join(work, 'm1-roster-out'),
        ),
      /rosterMix|policy/,
    )

    const thinking = await generate('m1-think', 'm1-think', {
      thinkingTimeMs: {
        question: { minMs: 10, medianMs: 20, maxMs: 30 },
      },
    })
    await assert.rejects(
      () =>
        mergeCorpora(
          [first.outDir, thinking.outDir],
          join(work, 'm1-think-out'),
        ),
      /thinkingTimeMs/,
    )

    const waiting = await generate('m1-wait', 'm1-wait', {
      waitPerMille: { question: 20 },
    })
    await assert.rejects(
      () =>
        mergeCorpora([first.outDir, waiting.outDir], join(work, 'm1-wait-out')),
      /waitPerMille/,
    )

    const transitions = await generate('m1-limit', 'm1-limit', {
      transitionLimit: 40,
    })
    await assert.rejects(
      () =>
        mergeCorpora(
          [first.outDir, transitions.outDir],
          join(work, 'm1-limit-out'),
        ),
      /transitionLimit/,
    )

    const salted = await generate('m1-salt', 'm1-salt', { splitSalt: 'other' })
    await assert.rejects(
      () =>
        mergeCorpora([first.outDir, salted.outDir], join(work, 'm1-salt-out')),
      /splitSalt/,
    )

    const otherSeed = await generate('m1-seed', 'm1-seed', {}, OTHER_SEED)
    await assert.rejects(
      () =>
        mergeCorpora(
          [first.outDir, otherSeed.outDir],
          join(work, 'm1-seed-out'),
        ),
      /master seeds differ/,
    )
    const independent = await mergeCorpora(
      [first.outDir, otherSeed.outDir],
      join(work, 'm1-seed-ok'),
      1,
      { seedWorkflow: 'independent' },
    )
    assert.equal(independent.sources.length, 2)

    const duplicateNs = await generate('m1-dup', 'm1-a')
    await assert.rejects(
      () =>
        mergeCorpora(
          [first.outDir, duplicateNs.outDir],
          join(work, 'm1-dup-out'),
        ),
      /duplicate corpus namespace|equivalent|duplicate game/,
    )

    const tampered = join(work, 'm1-tampered')
    cpSync(compatible.outDir, tampered, { recursive: true })
    const restricted = JSON.parse(
      readFileSync(join(tampered, 'restricted-corpus.json'), 'utf8'),
    ) as { config: { generation: { transitionLimit: number } } }
    restricted.config.generation.transitionLimit = 12
    writeFileSync(
      join(tampered, 'restricted-corpus.json'),
      `${JSON.stringify(restricted, null, 2)}\n`,
    )
    await assert.rejects(() =>
      mergeCorpora([first.outDir, tampered], join(work, 'm1-tampered-out')),
    )

    const published = join(work, 'm1-reverify')
    await mergeCorpora([first.outDir, compatible.outDir], published)
    const sourceRestricted = JSON.parse(
      readFileSync(join(compatible.outDir, 'restricted-corpus.json'), 'utf8'),
    ) as { config: { generation: { waitPerMille: { question: number } } } }
    sourceRestricted.config.generation.waitPerMille.question = 99
    writeFileSync(
      join(compatible.outDir, 'restricted-corpus.json'),
      `${JSON.stringify(sourceRestricted, null, 2)}\n`,
    )
    const report = await verifyCorpus(published)
    assert.ok(report.failures.length > 0)
  })

  it('validates provenance, completeness and portable export', async () => {
    const first = await generate('h2-a', 'h2-a')
    const second = await generate('h2-b', 'h2-b')
    const views = join(work, 'h2-views')
    const exported = await exportCorpusViews(first.outDir, views, 'all')
    assert.ok(exported.views > 0)
    assert.equal(exported.views, first.manifest.playerActions)
    const report = await validateViewDirectory(views, {
      requireProvenance: true,
    })
    assert.deepEqual(report.failures, [])

    const records = readViews(views)
    for (const record of records) {
      const input = record.input as Record<string, unknown>
      assert.equal('masterSeed' in input, false)
      assert.equal('fingerprint' in input, false)
      assert.equal('dealGroupId' in input, false)
      assert.equal(
        record.metadata &&
          (record.metadata as { disposition: string }).disposition,
        'ACT',
      )
    }

    const missing = join(work, 'h2-missing')
    cpSync(views, missing, { recursive: true })
    rmSync(join(missing, 'restricted-provenance.json'))
    const missingReport = await validateViewDirectory(missing, {
      requireProvenance: true,
    })
    assert.ok(missingReport.failures.some((item) => item.includes('missing')))

    const mutate = async (
      name: string,
      edit: (provenance: Record<string, unknown>) => void,
      pattern: RegExp,
    ) => {
      const directory = join(work, name)
      cpSync(views, directory, { recursive: true })
      const provenance = JSON.parse(
        readFileSync(join(directory, 'restricted-provenance.json'), 'utf8'),
      ) as Record<string, unknown>
      edit(provenance)
      writeFileSync(
        join(directory, 'restricted-provenance.json'),
        `${JSON.stringify(provenance, null, 2)}\n`,
      )
      const result = await validateViewDirectory(directory, {
        requireProvenance: true,
      })
      assert.ok(
        result.failures.some((item) => pattern.test(item)),
        `${name}: ${result.failures.join('; ')}`,
      )
    }

    await mutate(
      'h2-version',
      (provenance) => {
        provenance.schemaVersion = 'literature-view-provenance/0'
      },
      /unsupported provenance version|integrity/,
    )
    await mutate(
      'h2-fields',
      (provenance) => {
        delete provenance.eligibilityContract
      },
      /eligibility|integrity|missing/,
    )
    await mutate(
      'h2-dup',
      (provenance) => {
        const deals = provenance.deals as unknown[]
        provenance.deals = [...deals, deals[0]]
      },
      /duplicate provenance game|integrity/,
    )
    await mutate(
      'h2-unexpected',
      (provenance) => {
        const deals = provenance.deals as Record<string, unknown>[]
        provenance.deals = [
          ...deals,
          { ...deals[0], gameId: 'unexpected-game' },
        ]
      },
      /unexpected provenance game|integrity/,
    )
    await mutate(
      'h2-absent',
      (provenance) => {
        provenance.deals = []
      },
      /missing from provenance|integrity/,
    )
    await mutate(
      'h2-deal',
      (provenance) => {
        const deals = provenance.deals as Record<string, unknown>[]
        deals[0].dealGroupId = 'wrong-deal'
      },
      /deal-group|integrity/,
    )
    await mutate(
      'h2-split',
      (provenance) => {
        const deals = provenance.deals as Record<string, unknown>[]
        deals[0].split = deals[0].split === 'train' ? 'test' : 'train'
      },
      /split assignment|integrity/,
    )
    await mutate(
      'h2-fingerprint',
      (provenance) => {
        const deals = provenance.deals as Record<string, unknown>[]
        deals[0].fingerprint = 'nope'
      },
      /fingerprint|integrity/,
    )
    await mutate(
      'h2-related',
      (provenance) => {
        const deals = provenance.deals as Record<string, unknown>[]
        deals[0].relatedDealKey = 'nope'
      },
      /related-deal|integrity/,
    )
    await mutate(
      'h2-count',
      (provenance) => {
        provenance.views = Number(provenance.views) + 1
      },
      /record count|integrity/,
    )
    await mutate(
      'h2-eligibility',
      (provenance) => {
        provenance.eligibilityContract = 'literature-imitation-eligibility/0'
      },
      /eligibility-contract|integrity/,
    )
    await mutate(
      'h2-generator',
      (provenance) => {
        const versions = provenance.versions as Record<string, unknown>
        versions.generatorVersion = '0.0.0'
      },
      /integrity/,
    )
    await mutate(
      'h2-engine',
      (provenance) => {
        const versions = provenance.versions as Record<string, unknown>
        versions.engineSourceHash = '0'.repeat(64)
      },
      /integrity/,
    )
    await mutate(
      'h2-memory',
      (provenance) => {
        const versions = provenance.versions as Record<string, unknown>
        versions.memoryVersion = 'symbolic-v0'
      },
      /integrity/,
    )

    const manifestTamper = join(work, 'h2-manifest')
    cpSync(views, manifestTamper, { recursive: true })
    const manifest = JSON.parse(
      readFileSync(join(manifestTamper, 'manifest.json'), 'utf8'),
    ) as { views: number }
    writeFileSync(
      join(manifestTamper, 'manifest.json'),
      `${JSON.stringify({ ...manifest, views: manifest.views }, null, 2)}\n `,
    )
    const manifestReport = await validateViewDirectory(manifestTamper, {
      requireProvenance: true,
    })
    assert.ok(
      manifestReport.failures.some((item) => item.includes('integrity')),
    )

    const shardTamper = join(work, 'h2-shard')
    cpSync(views, shardTamper, { recursive: true })
    const shard = readdirSync(join(shardTamper, 'block-00000')).find((name) =>
      name.endsWith('.gz'),
    )
    writeFileSync(join(shardTamper, 'block-00000', shard ?? 'missing'), 'nope')
    const shardReport = await validateViewDirectory(shardTamper, {
      requireProvenance: true,
    })
    assert.ok(shardReport.failures.length > 0)

    const train = join(work, 'h2-train')
    const validation = join(work, 'h2-validation')
    const testSplit = join(work, 'h2-test')
    const trainExport = await exportCorpusViews(first.outDir, train, 'train')
    const validationExport = await exportCorpusViews(
      first.outDir,
      validation,
      'validation',
    )
    const testExport = await exportCorpusViews(first.outDir, testSplit, 'test')
    assert.equal(
      trainExport.views + validationExport.views + testExport.views,
      exported.views,
    )
    for (const directory of [train, validation, testSplit]) {
      const splitReport = await validateViewDirectory(directory, {
        requireProvenance: true,
      })
      assert.deepEqual(splitReport.failures, [])
    }

    const rewriteShard = (
      temporary: string,
      edit: (lines: string[]) => string[],
    ) => {
      const block = join(temporary, 'block-00000')
      const shard = readdirSync(block).find((name) => name.endsWith('.gz'))
      const path = join(block, shard ?? 'missing')
      const lines = gunzipSync(readFileSync(path))
        .toString('utf8')
        .split('\n')
        .filter((line) => line.trim())
      const next = edit(lines)
      const text = next.map((line) => `${line}\n`).join('')
      writeFileSync(path, gzipSync(text))
      const blockManifest = JSON.parse(
        readFileSync(join(block, 'manifest.json'), 'utf8'),
      ) as {
        views: number
        files: { path: string; rows: number; contentSha256: string }[]
      }
      blockManifest.views = next.length
      blockManifest.files[0].rows = next.length
      blockManifest.files[0].contentSha256 = createHash('sha256')
        .update(text)
        .digest('hex')
      writeFileSync(
        join(block, 'manifest.json'),
        `${JSON.stringify(blockManifest, null, 2)}\n`,
      )
      const root = JSON.parse(
        readFileSync(join(temporary, 'manifest.json'), 'utf8'),
      ) as { views: number; blocks: { views: number }[] }
      root.views = next.length
      root.blocks[0].views = next.length
      writeFileSync(
        join(temporary, 'manifest.json'),
        `${JSON.stringify(root, null, 2)}\n`,
      )
      const provenance = JSON.parse(
        readFileSync(join(temporary, 'restricted-provenance.json'), 'utf8'),
      ) as Record<string, unknown>
      provenance.views = next.length
      delete provenance.integritySha256
      writeFileSync(
        join(temporary, 'restricted-provenance.json'),
        `${JSON.stringify(bindProvenanceIntegrity(temporary, provenance as never), null, 2)}\n`,
      )
    }

    await assert.rejects(() =>
      exportCorpusViews(first.outDir, join(work, 'h2-omit'), 'all', {
        afterExportWrite: (temporary) => {
          rewriteShard(temporary, (lines) => lines.slice(1))
        },
      }),
    )
    await assert.rejects(() =>
      exportCorpusViews(first.outDir, join(work, 'h2-dup-decision'), 'all', {
        afterExportWrite: (temporary) => {
          rewriteShard(temporary, (lines) => [...lines, lines[0]])
        },
      }),
    )
    await assert.rejects(() =>
      exportCorpusViews(
        first.outDir,
        join(work, 'h2-unexpected-decision'),
        'all',
        {
          afterExportWrite: (temporary) => {
            rewriteShard(temporary, (lines) => {
              const extra = JSON.parse(lines[0]) as { decisionId: string }
              extra.decisionId = `${extra.decisionId}-extra`
              return [...lines, JSON.stringify(extra)]
            })
          },
        },
      ),
    )

    const merged = join(work, 'h2-merged')
    await mergeCorpora([first.outDir, second.outDir], merged)
    const mergedViews = join(work, 'h2-merged-views')
    const mergedExport = await exportCorpusViews(merged, mergedViews, 'all')
    assert.equal(
      mergedExport.views,
      first.manifest.playerActions + second.manifest.playerActions,
    )
    const portable = join(work, 'h2-portable')
    cpSync(mergedViews, portable, { recursive: true })
    const portableReport = await validateViewDirectory(portable, {
      requireProvenance: true,
    })
    assert.deepEqual(portableReport.failures, [])

    const viewsA = join(work, 'h2-views-a')
    const viewsB = join(work, 'h2-views-b')
    await exportCorpusViews(first.outDir, viewsA, 'all')
    await exportCorpusViews(second.outDir, viewsB, 'all')
    const combined = await mergeViews(
      [viewsA, viewsB],
      join(work, 'h2-views-merged'),
    )
    assert.equal(combined.views, mergedExport.views)

    const drifted = join(work, 'h2-drift-views')
    cpSync(viewsB, drifted, { recursive: true })
    const driftedProvenance = JSON.parse(
      readFileSync(join(drifted, 'restricted-provenance.json'), 'utf8'),
    ) as { versions: { generatorVersion: string } }
    driftedProvenance.versions.generatorVersion = '0.0.0'
    writeFileSync(
      join(drifted, 'restricted-provenance.json'),
      `${JSON.stringify(driftedProvenance, null, 2)}\n`,
    )
    await assert.rejects(() =>
      mergeViews([viewsA, drifted], join(work, 'h2-drift-out')),
    )

    await assert.rejects(() => exportCorpusViews(first.outDir, views, 'all'))
    await assert.rejects(() =>
      exportCorpusViews(
        first.outDir,
        join(first.outDir, 'views-inside'),
        'all',
      ),
    )
    const sourceViewHashes = fileHashes(views)
    await assert.rejects(() => mergeViews([viewsA, viewsB], viewsA))
    assert.deepEqual(fileHashes(views), sourceViewHashes)

    await assert.rejects(() =>
      exportCorpusViews(first.outDir, join(work, 'h2-export-fail'), 'all', {
        beforePublish: () => {
          throw new Error('interrupted export')
        },
      }),
    )
    assert.equal(
      existsSync(join(work, 'h2-export-fail', 'manifest.json')),
      false,
    )
    assert.equal(existsSync(join(first.outDir, 'manifest.json')), true)
  })
})
