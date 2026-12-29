import assert from 'node:assert/strict'
import {
  cpSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { after, describe, it } from 'node:test'
import {
  dealFingerprint,
  exportCorpusViews,
  mergeCorpora,
  mergeViews,
  productionDealConflicts,
  relatedDealKey,
  resolveProductionConfig,
  runCorpus,
  teamSwapOwners,
  verifyCorpus,
} from '../src/index.ts'
import { PLAIN, TEST_SEED } from './helpers.ts'

const work = mkdtempSync(join(tmpdir(), 'literature-merge-'))

after(() => rmSync(work, { recursive: true, force: true }))

function production(corpus: string, games = 4) {
  return resolveProductionConfig({
    ...PLAIN,
    corpus,
    games,
    blockSize: 2,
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

const owners = Array.from({ length: 54 }, (_, index) => (index * 5) % 6)

function deal(
  gameId: string,
  dealGroupId: string,
  split: string,
  cards = owners,
) {
  return {
    gameId,
    dealGroupId,
    split,
    fingerprint: dealFingerprint(cards),
    relatedDealKey: relatedDealKey(cards),
  }
}

describe('verified corpus merge', () => {
  it('merges two independent corpora and exports combined views', async () => {
    const first = await generate('merge-a', 'merge-a')
    const second = await generate('merge-b', 'merge-b')
    const merged = join(work, 'merged')
    const manifest = await mergeCorpora([first.outDir, second.outDir], merged)
    assert.equal(manifest.games, first.manifest.games + second.manifest.games)
    assert.equal(
      manifest.playerActions,
      first.manifest.playerActions + second.manifest.playerActions,
    )
    const report = await verifyCorpus(merged)
    assert.deepEqual(report.failures, [])
    assert.equal(report.games, manifest.games)
    const views = join(work, 'merged-views')
    const exported = await exportCorpusViews(merged, views, 'all')
    assert.equal(exported.views, manifest.playerActions)
    const firstViews = join(work, 'views-a')
    const secondViews = join(work, 'views-b')
    await exportCorpusViews(first.outDir, firstViews, 'all')
    await exportCorpusViews(second.outDir, secondViews, 'all')
    const combined = await mergeViews(
      [firstViews, secondViews],
      join(work, 'views-merged'),
    )
    assert.equal(combined.views, exported.views)
  })

  it('rejects the same corpus twice, corruption and version drift', async () => {
    const first = await generate('dup-a', 'dup-a')
    await assert.rejects(() =>
      mergeCorpora([first.outDir, first.outDir], join(work, 'dup-out')),
    )

    const corrupt = join(work, 'corrupt')
    cpSync(first.outDir, corrupt, { recursive: true })
    writeFileSync(join(corrupt, 'manifest.json'), '{}\n')
    const second = await generate('dup-b', 'dup-b')
    await assert.rejects(() =>
      mergeCorpora([corrupt, second.outDir], join(work, 'corrupt-out')),
    )

    const drifted = join(work, 'drifted')
    cpSync(second.outDir, drifted, { recursive: true })
    const restricted = JSON.parse(
      readFileSync(join(drifted, 'restricted-corpus.json'), 'utf8'),
    ) as { versions: { generatorVersion: string } }
    restricted.versions.generatorVersion = '0.0.0'
    writeFileSync(
      join(drifted, 'restricted-corpus.json'),
      `${JSON.stringify(restricted, null, 2)}\n`,
    )
    const manifest = JSON.parse(
      readFileSync(join(drifted, 'manifest.json'), 'utf8'),
    ) as { versions: { generatorVersion: string } }
    manifest.versions.generatorVersion = '0.0.0'
    writeFileSync(
      join(drifted, 'manifest.json'),
      `${JSON.stringify(manifest, null, 2)}\n`,
    )
    await assert.rejects(() =>
      mergeCorpora([first.outDir, drifted], join(work, 'drift-out')),
    )
  })

  it('rejects equivalent deals, split conflicts and bad statistics', async () => {
    const rotated = owners.map((owner) => (owner + 1) % 6)
    const swapped = teamSwapOwners(owners)
    assert.ok(
      productionDealConflicts([
        deal('g1', 'deal-a', 'train'),
        deal('g2', 'deal-b', 'train'),
      ]).some((item) => item.includes('equivalent')),
    )
    assert.ok(
      productionDealConflicts([
        deal('g1', 'deal-a', 'train'),
        deal('g2', 'deal-b', 'train', rotated),
      ]).some((item) => item.includes('equivalent')),
    )
    assert.ok(
      productionDealConflicts([
        deal('g1', 'deal-a', 'train'),
        deal('g2', 'deal-b', 'validation', swapped),
      ]).length > 0,
    )
    assert.deepEqual(
      productionDealConflicts([
        deal('g1', 'family', 'train'),
        deal('g2', 'family', 'train', rotated),
      ]),
      [],
    )

    const first = await generate('stats-a', 'stats-a')
    const second = await generate('stats-b', 'stats-b')
    const broken = JSON.parse(
      readFileSync(join(first.outDir, 'manifest.json'), 'utf8'),
    ) as { playerActions: number }
    broken.playerActions += 1
    writeFileSync(
      join(first.outDir, 'manifest.json'),
      `${JSON.stringify(broken, null, 2)}\n`,
    )
    await assert.rejects(() =>
      mergeCorpora([first.outDir, second.outDir], join(work, 'stats-out')),
    )
  })
})
