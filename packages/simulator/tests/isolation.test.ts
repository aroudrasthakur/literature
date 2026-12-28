import assert from 'node:assert/strict'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { after, describe, it } from 'node:test'
import {
  dealFingerprint,
  isolateCorpora,
  relatedDealKey,
  resolveProductionConfig,
  runCorpus,
  splitConflicts,
  teamSwapOwners,
  verifyCorpus,
  verifyDataset,
} from '../src/index.ts'
import { PLAIN, TEST_SEED } from './helpers.ts'

const work = mkdtempSync(join(tmpdir(), 'literature-isolation-'))

after(() => rmSync(work, { recursive: true, force: true }))

const owners = Array.from({ length: 54 }, (_, index) => (index * 5) % 6)

function entry(
  gameId: string,
  split: string,
  dealGroupId: string,
  deal = owners,
) {
  return {
    gameId,
    dealGroupId,
    split,
    fingerprint: dealFingerprint(deal),
    relatedDealKey: relatedDealKey(deal),
  }
}

describe('split isolation', () => {
  it('detects identical deals, rotations and team swaps across splits', () => {
    const train = entry('g1', 'train', 'deal-a')
    assert.ok(
      splitConflicts([train, entry('g2', 'test', 'deal-a')]).some((item) =>
        item.includes('dealGroupId'),
      ),
    )
    assert.ok(
      splitConflicts([
        train,
        {
          ...entry('g3', 'validation', 'deal-b'),
          fingerprint: train.fingerprint,
          relatedDealKey: train.relatedDealKey,
        },
      ]).some((item) => item.includes('fingerprint')),
    )
    const rotated = owners.map((owner) => (owner + 2) % 6)
    assert.equal(dealFingerprint(rotated), train.fingerprint)
    const swapped = teamSwapOwners(owners)
    assert.notEqual(dealFingerprint(swapped), train.fingerprint)
    assert.equal(relatedDealKey(swapped), train.relatedDealKey)
    assert.ok(
      splitConflicts([train, entry('g4', 'test', 'deal-c', swapped)]).some(
        (item) => item.includes('relatedDealKey'),
      ),
    )
  })

  it('detects missing deal groups, duplicate games and parent copies', () => {
    const parent = entry('parent', 'train', 'family')
    assert.ok(
      splitConflicts([{ ...parent, dealGroupId: '' }]).some((item) =>
        item.includes('missing dealGroupId'),
      ),
    )
    assert.ok(
      splitConflicts([parent, { ...parent, split: 'test' }]).some((item) =>
        item.includes('duplicate game'),
      ),
    )
    assert.ok(
      splitConflicts([
        parent,
        entry('child', 'validation', 'family'),
        entry('grandchild', 'test', 'family'),
      ]).length >= 2,
    )
  })

  it('keeps stored splits after resume and isolates two corpora', async () => {
    const config = resolveProductionConfig({
      ...PLAIN,
      corpus: 'isolation-a',
      games: 2,
      blockSize: 1,
      shards: 1,
    })
    const first = join(work, 'corpus-a')
    await runCorpus({
      masterSeed: TEST_SEED,
      config,
      outDir: first,
      workers: 1,
    })
    rmSync(join(first, 'manifest.json'))
    await runCorpus({
      masterSeed: TEST_SEED,
      config,
      outDir: first,
      workers: 1,
      resume: true,
    })
    const report = await verifyCorpus(first)
    assert.deepEqual(report.failures, [])

    const second = join(work, 'corpus-b')
    await runCorpus({
      masterSeed: TEST_SEED,
      config: resolveProductionConfig({
        ...PLAIN,
        corpus: 'isolation-b',
        games: 2,
        blockSize: 1,
        shards: 1,
      }),
      outDir: second,
      workers: 1,
    })
    const isolated = await isolateCorpora([first, second])
    assert.deepEqual(isolated, [])

    const firstDeals = (await verifyDataset(join(first, 'blocks/block-00000')))
      .deals
    const planted = firstDeals.map((deal) => ({
      ...deal,
      gameId: `${deal.gameId.slice(0, 31)}f`,
      split: deal.split === 'train' ? 'test' : 'train',
    }))
    assert.ok(
      splitConflicts([...firstDeals, ...planted]).some((item) =>
        item.includes('dealGroupId'),
      ),
    )
  })

  it('detects planted cross-block and cross-shard split conflicts', async () => {
    const blocked = join(work, 'cross-block')
    await runCorpus({
      masterSeed: TEST_SEED,
      config: resolveProductionConfig({
        ...PLAIN,
        corpus: 'isolation-blocks',
        games: 2,
        blockSize: 1,
        shards: 2,
      }),
      outDir: blocked,
      workers: 1,
    })
    const left = (await verifyDataset(join(blocked, 'blocks/block-00000')))
      .deals
    const right = (await verifyDataset(join(blocked, 'blocks/block-00001')))
      .deals
    assert.ok(left.length > 0 && right.length > 0)
    const plantedBlock = {
      ...left[0],
      gameId: `${left[0].gameId.slice(0, 31)}e`,
      split: left[0].split === 'train' ? 'validation' : 'train',
    }
    assert.ok(splitConflicts([...left, plantedBlock]).length > 0)

    const sharded = join(work, 'cross-shard')
    await runCorpus({
      masterSeed: TEST_SEED,
      config: resolveProductionConfig({
        ...PLAIN,
        corpus: 'isolation-shards',
        games: 2,
        blockSize: 2,
        shards: 2,
      }),
      outDir: sharded,
      workers: 1,
    })
    const shardDeals = (
      await verifyDataset(join(sharded, 'blocks/block-00000'))
    ).deals
    const plantedShard = {
      ...shardDeals[0],
      gameId: `${shardDeals[0].gameId.slice(0, 31)}d`,
      split: shardDeals[0].split === 'test' ? 'train' : 'test',
    }
    assert.ok(splitConflicts([...shardDeals, plantedShard]).length > 0)
  })
})
