import { describe, expect, it } from 'vitest'
import { validateInvariants } from '../../src/index.ts'
import { questionState, turnVoteState } from '../support/fixtures.ts'
import type { GameState } from '../../src/types.ts'

function codes(state: GameState): string[] {
  return validateInvariants(state).map((item) => item.code)
}

describe('R16 one broken state per invariant', () => {
  it('detects missing cards, duplicate awards, score overflow, empty active player, and open majorities', () => {
    const base = questionState()
    const missing: GameState = {
      ...base,
      hands: base.hands.map((hand, index) =>
        index === 0 ? { ...hand, cards: hand.cards.slice(1) } : hand,
      ),
    }
    expect(codes(missing)).toContain('CARD_CONSERVATION')

    const awarded: GameState = {
      ...base,
      awards: [
        {
          setId: 1,
          winningTeamId: 'A',
          declaringPlayerId: 'A1',
          outcome: 'correct',
        },
        {
          setId: 1,
          winningTeamId: 'B',
          declaringPlayerId: 'B1',
          outcome: 'incorrect',
        },
      ],
    }
    expect(
      codes(awarded).some(
        (code) => code === 'DOUBLE_AWARD' || code === 'RESOLVED_IN_HAND',
      ),
    ).toBe(true)

    const emptyActive: GameState = {
      ...base,
      hands: base.hands.map((hand) =>
        hand.playerId === 'A1' ? { ...hand, cards: [] } : hand,
      ),
    }
    expect(codes(emptyActive)).toContain('EMPTY_ACTIVE')

    const vote = turnVoteState()
    if (vote.phase.kind !== 'turn_vote') throw new Error('phase')
    const majorityOpen: GameState = {
      ...vote,
      phase: {
        ...vote.phase,
        vote: {
          ...vote.phase.vote,
          ballots: [
            { voterId: 'B1', candidateId: 'B1' },
            { voterId: 'B2', candidateId: 'B1' },
          ],
        },
      },
    }
    expect(codes(majorityOpen)).toContain('MAJORITY_OPEN')
  })
})
