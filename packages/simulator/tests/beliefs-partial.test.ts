import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { deduce, POLICIES } from '../src/index.ts'
import type { PolicyInput } from '../src/index.ts'
import { play } from './helpers.ts'

function recorded(gameIndex: number): PolicyInput[] {
  const calls: PolicyInput[] = []
  play(
    gameIndex,
    { rosterMix: [{ weight: 1, seats: ['heuristic-balanced'] }] },
    {
      policyFor: () => ({
        id: POLICIES['heuristic-balanced'].id,
        decide: (input) => {
          calls.push(input)
          return POLICIES['heuristic-balanced'].decide(input)
        },
      }),
    },
  )
  return calls
}

describe('partial-memory beliefs', () => {
  it('keeps finite rows that sum to 1 after a gap', () => {
    const input = recorded(1)[8]
    const gapped = deduce(
      input.observation,
      {
        ...input.memory,
        publicEvents: input.memory.publicEvents.filter(
          ({ eventIndex }) => eventIndex !== 2,
        ),
      },
      'full',
      50,
    )
    for (let card = 0; card < 54; card += 1) {
      const row = gapped.chance[card]
      const total = row.reduce((sum, value) => sum + value, 0)
      if (total === 0) continue
      assert.ok(Math.abs(total - 1) < 1e-9)
      assert.ok(row.every((value) => Number.isFinite(value) && value >= 0))
    }
  })

  it('places the current hand at self when the initial hand is gone', () => {
    const input = recorded(0)[4]
    const beliefs = deduce(
      input.observation,
      {
        ...input.memory,
        ownEvents: input.memory.ownEvents.filter(
          ({ event }) => event.kind !== 'initial_hand',
        ),
      },
      'full',
      50,
    )
    const held = beliefs.known.filter((seat) => seat === beliefs.self).length
    assert.equal(held, input.observation.ownHand.length)
    for (let card = 0; card < 54; card += 1) {
      if (beliefs.known[card] === beliefs.self) {
        assert.equal(beliefs.chance[card][beliefs.self], 1)
      }
    }
  })
})
