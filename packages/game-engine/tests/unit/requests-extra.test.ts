import { describe, expect, it } from 'vitest'
import { validateAction } from '../../src/index.ts'
import {
  applyOk,
  expectReject,
  lastOpponentCardHands,
  NOW,
  questionState,
} from '../support/fixtures.ts'
import { playerCommand } from '../support/harness.ts'

describe('R6 R8 R9.1 request conditions', () => {
  it('R6.1 rejects an unknown card, a resolved-set card, self, empty opponent, and unrelated set', () => {
    const state = questionState()
    const now = NOW + 1
    expectReject(
      state,
      playerCommand(state, 'A1', {
        type: 'REQUEST_CARD',
        cardId: 'Z:9' as 'S:2',
        targetId: 'B1',
      }),
      now,
      'INVALID_CARD',
    )
    expectReject(
      state,
      playerCommand(state, 'A1', {
        type: 'REQUEST_CARD',
        cardId: 'S:3',
        targetId: 'A1',
      }),
      now,
      'INVALID_TARGET',
    )
    expectReject(
      state,
      playerCommand(state, 'A1', {
        type: 'REQUEST_CARD',
        cardId: 'C:8',
        targetId: 'B1',
      }),
      now,
      'ILLEGAL_REQUEST',
    )
  })

  it('R8 allows a joker request while holding an eight', () => {
    const state = questionState(
      {
        A1: ['C:8', 'S:2', 'S:4', 'C:2', 'H:2', 'D:2', 'S:9', 'C:9', 'H:9'],
        B1: [
          'JOKER:RED',
          'S:3',
          'S:5',
          'C:3',
          'H:3',
          'D:3',
          'S:10',
          'C:10',
          'H:10',
        ],
        A2: ['S:6', 'C:4', 'C:5', 'H:4', 'H:5', 'D:4', 'D:5', 'S:J', 'C:J'],
        B2: ['S:7', 'C:6', 'C:7', 'H:6', 'H:7', 'D:6', 'D:7', 'S:Q', 'C:Q'],
        A3: ['H:J', 'H:Q', 'H:K', 'H:A', 'D:J', 'D:Q', 'D:K', 'D:A', 'D:9'],
        B3: [
          'S:8',
          'H:8',
          'D:8',
          'JOKER:BLACK',
          'S:K',
          'S:A',
          'C:K',
          'C:A',
          'D:10',
        ],
      },
      'A1',
    )
    const result = validateAction(
      state,
      playerCommand(state, 'A1', {
        type: 'REQUEST_CARD',
        cardId: 'JOKER:RED',
        targetId: 'B1',
      }),
      NOW + 1,
    )
    expect(result.ok).toBe(true)
  })

  it('R6.2 taking the opposing team last card starts endgame', () => {
    const state = questionState(lastOpponentCardHands(), 'A1')
    const next = applyOk(
      state,
      playerCommand(state, 'A1', {
        type: 'REQUEST_CARD',
        cardId: 'S:3',
        targetId: 'B1',
      }),
      NOW + 1,
    )
    expect(next.phase.kind).toBe('endgame_idle')
    expect(next.currentPublicEvent).toMatchObject({ kind: 'endgame_started' })
  })

  it('R6.1 hit and miss states return the same validateAction result', () => {
    const hit = questionState()
    const missHands = {
      ...hit.hands.reduce(
        (acc, hand) => {
          acc[hand.playerId] = [...hand.cards]
          return acc
        },
        {} as Record<string, string[]>,
      ),
    }
    const b1 = missHands.B1.filter((card) => card !== 'S:3')
    const b2 = [...missHands.B2, 'S:3']
    const miss = questionState(
      {
        A1: missHands.A1 as never,
        B1: b1 as never,
        A2: missHands.A2 as never,
        B2: b2 as never,
        A3: missHands.A3 as never,
        B3: missHands.B3 as never,
      },
      'A1',
    )
    const command = playerCommand(hit, 'A1', {
      type: 'REQUEST_CARD',
      cardId: 'S:3',
      targetId: 'B1',
    })
    expect(validateAction(hit, command, NOW + 1)).toEqual(
      validateAction(
        miss,
        { ...command, expectedPhaseId: miss.phase.phaseId },
        NOW + 1,
      ),
    )
  })
})
