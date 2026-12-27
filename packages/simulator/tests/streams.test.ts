import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  boundedInt,
  createStream,
  newMasterSeed,
  opaqueId,
  parseMasterSeed,
} from '../src/index.ts'
import type { StreamAddress } from '../src/index.ts'
import { TEST_SEED } from './helpers.ts'

const ADDRESS: StreamAddress = {
  masterSeed: TEST_SEED,
  corpus: 'test',
  scope: 'game',
  index: 3,
  stream: 'policy',
  seat: 2,
}

describe('random streams', () => {
  it('repeats the same words for the same address and position', () => {
    assert.deepEqual(
      createStream(ADDRESS).words(40, 5),
      createStream(ADDRESS).words(40, 5),
    )
  })

  it('gives different words for any change of address or position', () => {
    const variants: StreamAddress[] = [
      { ...ADDRESS, masterSeed: newMasterSeed() },
      { ...ADDRESS, corpus: 'holdout' },
      { ...ADDRESS, scope: 'deal' },
      { ...ADDRESS, index: 4 },
      { ...ADDRESS, stream: 'timing' },
      { ...ADDRESS, seat: 3 },
      { ...ADDRESS, seat: undefined },
    ]
    const outputs = [ADDRESS, ...variants].map((address) =>
      createStream(address).words(8, 5).join(),
    )
    outputs.push(createStream(ADDRESS).words(8, 6).join())
    outputs.push(createStream(ADDRESS).words(8, 5, 1).join())
    assert.equal(new Set(outputs).size, outputs.length)
  })

  it('does not let one position shift another', () => {
    const stream = createStream(ADDRESS)
    const expected = stream.words(8, 9)
    const source = stream.source(8)
    for (let i = 0; i < 100; i += 1) source.int(54)
    assert.deepEqual(stream.words(8, 9), expected)
  })

  it('crosses block boundaries without repeating', () => {
    const words = createStream(ADDRESS).words(2048, 0)
    assert.equal(new Set(words).size, words.length)
    assert.throws(() => createStream(ADDRESS).words(2049, 0), RangeError)
  })

  it('exposes only int on a source', () => {
    const source = createStream(ADDRESS).source(0)
    assert.deepEqual(Object.keys(source), ['int'])
    assert.ok(Object.isFrozen(source))
  })

  it('rejects malformed seeds without echoing them', () => {
    for (const bad of ['1', 'A'.repeat(64), `${'a'.repeat(63)}g`, 7]) {
      assert.throws(
        () => parseMasterSeed(bad),
        (error: Error) => !error.message.includes(String(bad)),
      )
    }
    assert.match(newMasterSeed(), /^[0-9a-f]{64}$/)
  })

  it('derives opaque, distinct game IDs', () => {
    const ids = Array.from({ length: 500 }, (_, index) =>
      opaqueId(TEST_SEED, 'test', 'game', index),
    )
    assert.equal(new Set(ids).size, ids.length)
    assert.ok(ids.every((id) => /^[0-9a-f]{32}$/.test(id)))
    assert.notEqual(ids[0], opaqueId(newMasterSeed(), 'test', 'game', 0))
  })
})

describe('bounded sampling', () => {
  const feed = (words: number[]) => () => {
    const word = words.shift()
    if (word === undefined) throw new Error('out of words')
    return word
  }

  it('discards the words that would bias the remainder', () => {
    for (const bound of [3, 6, 54, 1000, 2 ** 31 + 1]) {
      const limit = Math.floor(2 ** 32 / bound) * bound
      const words = [limit, 2 ** 32 - 1, limit - 1]
      assert.equal(boundedInt(feed(words), bound), bound - 1)
      assert.equal(words.length, 0, `bound ${bound} kept a biased word`)
    }
  })

  it('accepts every word when the bound divides the word range', () => {
    assert.equal(boundedInt(feed([2 ** 32 - 1]), 2 ** 32), 2 ** 32 - 1)
    assert.equal(boundedInt(feed([2 ** 32 - 1]), 8), 7)
  })

  it('draws no word for a bound of one', () => {
    assert.equal(boundedInt(feed([]), 1), 0)
  })

  it('rejects bounds that are not positive integers', () => {
    for (const bound of [0, -1, 1.5, 2 ** 32 + 1, Number.NaN]) {
      assert.throws(() => boundedInt(feed([0]), bound), RangeError)
    }
  })

  it('is uniform over real stream words', () => {
    const source = createStream(ADDRESS).source(1)
    const counts = Array<number>(7).fill(0)
    const draws = 1900
    for (let i = 0; i < draws; i += 1) counts[source.int(7)] += 1
    const expected = draws / 7
    const chiSquared = counts.reduce(
      (sum, count) => sum + (count - expected) ** 2 / expected,
      0,
    )
    // 6 degrees of freedom, 0.1% critical value.
    assert.ok(chiSquared < 22.46, `chi-squared ${chiSquared}`)
  })
})
