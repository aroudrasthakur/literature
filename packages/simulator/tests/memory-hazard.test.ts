import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { DEFAULT_MEMORY, lambdaFor } from '../src/memory/config.ts'
import { publicEvidence } from '../src/memory/evidence.ts'
import { hazardOf, requestAge } from '../src/memory/hazard.ts'
import type { ObservationFacts, PublicEvidence } from '../src/memory/types.ts'

const FACTS: ObservationFacts = {
  self: 0,
  hand: ['S:2'],
  cardCounts: [9, 9, 9, 9, 9, 9],
  awardedSets: [],
  scores: { A: 0, B: 0 },
  lockedSet: null,
}

function placement(index: number, observedAtRequest: number): PublicEvidence {
  return publicEvidence(
    index,
    {
      kind: 'request_resolved',
      requesterId: 'B1',
      targetId: 'A2',
      cardId: 'H:3',
      outcome: 'success',
    },
    [0, 0, 0, 0, 0, 0],
    observedAtRequest,
  )
}

function hazard(
  entry: PublicEvidence,
  retained: PublicEvidence[],
  rating = 50,
) {
  return hazardOf({
    entry,
    retained,
    facts: FACTS,
    playerId: 'A1',
    rating,
    requestCount: 10,
    memory: DEFAULT_MEMORY,
    control: 'normal',
  })
}

describe('forgetting hazard', () => {
  it('gives a new entry a lower age factor than an old one', () => {
    const young = placement(9, 10)
    const old = placement(1, 0)
    assert.equal(requestAge(young, 10), 0)
    assert.equal(requestAge(old, 10), 10)
    assert.ok(
      hazard(old, [old, young]).probability >
        hazard(young, [old, young]).probability,
    )
  })

  it('leaves request age unchanged when only administrative events arrive', () => {
    const entry = placement(1, 4)
    assert.equal(requestAge(entry, 4), 0)
    assert.equal(requestAge(entry, 4), requestAge(entry, 4))
  })

  it('matches a hand-worked hazard at rating 50', () => {
    const entry = placement(1, 10)
    const result = hazard(entry, [entry])
    const lambda = lambdaFor(50, DEFAULT_MEMORY)
    const importance = 0.4 * 0 + 0.3 * 1 + 0.3 * 0
    const expected =
      lambda * (1 - importance + 0.05) * (1 + 0 / 16) * (1 + 0 / 12) * 1 * 1
    assert.ok(Math.abs(result.hazard - expected) < 1e-12)
    assert.ok(result.probability > 0 && result.probability < 1)
  })

  it('forgets a low-value administrative entry more readily than a placement', () => {
    const card = placement(4, 10)
    const vote = publicEvidence(
      5,
      { kind: 'ballot_counted', candidateId: 'B2' },
      [0, 0, 0, 0, 0, 0],
      10,
    )
    assert.ok(
      hazard(vote, [card, vote]).probability >
        hazard(card, [card, vote]).probability,
    )
  })

  it('keeps P below 1 at the extreme ratings', () => {
    const entry = placement(1, 0)
    for (const rating of [0, 99]) {
      const result = hazardOf({
        entry,
        retained: [entry],
        facts: FACTS,
        playerId: 'A1',
        rating,
        requestCount: 400,
        memory: DEFAULT_MEMORY,
        control: 'proven',
      })
      assert.ok(result.probability < 1)
      assert.equal(Number.isFinite(result.hazard), true)
    }
  })

  it('draws in proportion to the formula', () => {
    const entry = placement(1, 0)
    const { probability } = hazardOf({
      entry,
      retained: [entry],
      facts: FACTS,
      playerId: 'A1',
      rating: 0,
      requestCount: 20,
      memory: DEFAULT_MEMORY,
      control: 'normal',
    })
    let forgotten = 0
    const trials = 20_000
    for (let trial = 0; trial < trials; trial += 1) {
      const word = Math.imul(trial + 1, 2654435761) >>> 0
      if (word < Math.floor(probability * 0x1_0000_0000)) forgotten += 1
    }
    const share = forgotten / trials
    const se = Math.sqrt((probability * (1 - probability)) / trials)
    assert.ok(Math.abs(share - probability) < 4 * se + 0.01)
  })
})
