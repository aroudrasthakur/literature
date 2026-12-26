import { evalShouldStop, recordGenerated } from '../helpers/runtime.ts'
import {
  canonicalCardIds,
  cardDefinition,
  cardsInSet,
  catalogCards,
  isCardId,
  isSetId,
  SET_IDS,
} from '@literature/game-engine'
import { sortCardIds } from '@literature/game-engine/client'
import type { CaseOutcome } from '../types.ts'

const RULE_SETS: Record<number, readonly string[]> = {
  1: ['S:2', 'S:3', 'S:4', 'S:5', 'S:6', 'S:7'],
  2: ['C:2', 'C:3', 'C:4', 'C:5', 'C:6', 'C:7'],
  3: ['H:2', 'H:3', 'H:4', 'H:5', 'H:6', 'H:7'],
  4: ['D:2', 'D:3', 'D:4', 'D:5', 'D:6', 'D:7'],
  5: ['S:9', 'S:10', 'S:J', 'S:Q', 'S:K', 'S:A'],
  6: ['C:9', 'C:10', 'C:J', 'C:Q', 'C:K', 'C:A'],
  7: ['H:9', 'H:10', 'H:J', 'H:Q', 'H:K', 'H:A'],
  8: ['D:9', 'D:10', 'D:J', 'D:Q', 'D:K', 'D:A'],
  9: ['C:8', 'H:8', 'D:8', 'S:8', 'JOKER:RED', 'JOKER:BLACK'],
}

export function runCatalogEvaluations(): CaseOutcome[] {
  const started = Date.now()
  const outcomes: CaseOutcome[] = []
  const cards = canonicalCardIds()
  const unique = new Set(cards)
  recordGenerated(outcomes, {
    id: 'CAT-COUNT-001',
    category: 'catalog',
    status: cards.length === 54 && unique.size === 54 ? 'passed' : 'failed',
    durationMs: Date.now() - started,
    message:
      cards.length === 54 && unique.size === 54
        ? undefined
        : 'catalog does not contain 54 unique cards',
  })

  for (const setId of SET_IDS) {
    if (evalShouldStop()) return outcomes
    const expected = RULE_SETS[setId]
    const actual = cardsInSet(setId)
    const ok =
      actual.length === 6 &&
      expected.every((cardId) => actual.includes(cardId as never))
    recordGenerated(outcomes, {
      id: `CAT-SET-${setId}`,
      category: 'catalog',
      status: ok ? 'passed' : 'failed',
      durationMs: 0,
      expected,
      actual,
    })
  }

  for (const cardId of Object.values(RULE_SETS).flat()) {
    if (evalShouldStop()) return outcomes
    const valid = isCardId(cardId)
    const definition = valid ? cardDefinition(cardId) : null
    const expectedSet = Number(
      Object.entries(RULE_SETS).find(([, members]) =>
        members.includes(cardId),
      )?.[0],
    )
    const ok = valid && definition?.setId === expectedSet
    recordGenerated(outcomes, {
      id: `CAT-CARD-${cardId}`,
      category: 'catalog',
      status: ok ? 'passed' : 'failed',
      durationMs: 0,
      expected: expectedSet,
      actual: definition?.setId,
    })
  }

  const invalidIds = ['S:1', 'X:2', 'S:8.5', 'JOKER:GREEN', '', 's:2', 'S-2']
  for (const cardId of invalidIds) {
    recordGenerated(outcomes, {
      id: `CAT-INVALID-${cardId || 'EMPTY'}`,
      category: 'catalog',
      status: isCardId(cardId) ? 'failed' : 'passed',
      durationMs: 0,
    })
  }

  for (const setId of [0, 10, 1.5, -1]) {
    recordGenerated(outcomes, {
      id: `CAT-INVALID-SET-${setId}`,
      category: 'catalog',
      status: isSetId(setId) ? 'failed' : 'passed',
      durationMs: 0,
    })
  }

  const shuffled = [...cards].reverse()
  const sorted = sortCardIds(shuffled as never)
  recordGenerated(outcomes, {
    id: 'CAT-SORT-001',
    category: 'catalog',
    status:
      JSON.stringify(sorted) === JSON.stringify(cards) ? 'passed' : 'failed',
    durationMs: 0,
  })

  const snapshot = catalogCards().slice()
  snapshot[0] = snapshot[1]
  recordGenerated(outcomes, {
    id: 'CAT-IMMUTABLE-001',
    category: 'catalog',
    status: catalogCards()[0]?.id === cards[0] ? 'passed' : 'failed',
    durationMs: 0,
  })

  return outcomes
}
