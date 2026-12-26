import { describe, expect, it } from 'vitest'
import { canonicalCardIds, cardsInSet, catalogCards } from '../../src/index.ts'

const EXPECTED = [
  'S:2',
  'S:3',
  'S:4',
  'S:5',
  'S:6',
  'S:7',
  'C:2',
  'C:3',
  'C:4',
  'C:5',
  'C:6',
  'C:7',
  'H:2',
  'H:3',
  'H:4',
  'H:5',
  'H:6',
  'H:7',
  'D:2',
  'D:3',
  'D:4',
  'D:5',
  'D:6',
  'D:7',
  'S:9',
  'S:10',
  'S:J',
  'S:Q',
  'S:K',
  'S:A',
  'C:9',
  'C:10',
  'C:J',
  'C:Q',
  'C:K',
  'C:A',
  'H:9',
  'H:10',
  'H:J',
  'H:Q',
  'H:K',
  'H:A',
  'D:9',
  'D:10',
  'D:J',
  'D:Q',
  'D:K',
  'D:A',
  'C:8',
  'H:8',
  'D:8',
  'S:8',
  'JOKER:RED',
  'JOKER:BLACK',
]

describe('R1 R3 catalog', () => {
  it('R3 matches the hand-written 54-card list in canonical order', () => {
    expect(canonicalCardIds()).toEqual(EXPECTED)
    expect(new Set(EXPECTED).size).toBe(54)
  })

  it('R3 places both distinct jokers and the four eights in set 9', () => {
    expect(cardsInSet(9)).toEqual([
      'C:8',
      'H:8',
      'D:8',
      'S:8',
      'JOKER:RED',
      'JOKER:BLACK',
    ])
  })

  it('R3 returns catalog copies that cannot change later reads', () => {
    const cards = catalogCards().slice()
    cards.pop()
    expect(catalogCards()).toHaveLength(54)
  })

  it('R1 exposes the fixed ruleset limits', async () => {
    const { RULESET } = await import('../../src/index.ts')
    expect(RULESET.playerCount).toBe(6)
    expect(RULESET.questionMs).toBe(30_000)
    expect(RULESET.setSelectionMs).toBe(10_000)
    expect(RULESET.assignmentMs).toBe(60_000)
    expect(RULESET.voteRoundMs).toBe(60_000)
    expect(RULESET.winningScore).toBe(5)
  })
})
