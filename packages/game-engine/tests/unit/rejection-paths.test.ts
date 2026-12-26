import { describe, expect, it } from 'vitest'
import { cardsInSet } from '../../src/catalog.ts'
import {
  applyAction,
  getCurrentDeadline,
  isGameFinished,
} from '../../src/index.ts'
import type { CardId, PlayerId } from '../../src/types.ts'
import {
  endgameIdleState,
  expectReject,
  finishedState,
  NOW,
  questionState,
  selectionState,
  teammateState,
} from '../support/fixtures.ts'
import { playerCommand, timeoutCommand } from '../support/harness.ts'
import { buildState, partition } from '../support/states.ts'

describe('reachable rejection and terminal paths', () => {
  it('rejects an unknown player id before applying a legal-looking action', () => {
    const state = questionState()
    expectReject(
      state,
      playerCommand(state, 'Z9', { type: 'START_DECLARATION' }),
      NOW + 1,
      'UNKNOWN_PLAYER',
    )
  })

  it('rejects set ids outside 1 through 9 during selection and endgame initiation', () => {
    const selection = selectionState()
    expectReject(
      selection,
      playerCommand(selection, 'A1', { type: 'SELECT_SET', setId: 10 as 1 }),
      NOW + 1,
      'INVALID_SET',
    )
    const idle = endgameIdleState()
    expectReject(
      idle,
      playerCommand(idle, 'A1', {
        type: 'INITIATE_ENDGAME_VOTE',
        setId: 10 as 1,
      }),
      NOW + 1,
      'INVALID_SET',
    )
  })

  it('rejects an endgame volunteer who does not hold the locked set', () => {
    const owners = {} as Record<CardId, PlayerId>
    for (const card of cardsInSet(1)) owners[card] = 'A1'
    const holders: PlayerId[] = ['A1', 'A2', 'A3']
    let index = 0
    for (const setId of [2, 3, 4, 5, 6, 7, 8, 9] as const) {
      for (const card of cardsInSet(setId)) {
        owners[card] = holders[index % 3]
        index += 1
      }
    }
    const state = buildState({
      hands: partition(owners),
      phase: {
        kind: 'endgame_vote',
        phaseId: 4,
        remainingTeamId: 'A',
        setId: 1,
        volunteers: [],
        vote: {
          round: 1,
          deadline: { startsAtMs: NOW, expiresAtMs: NOW + 60_000 },
          ballots: [],
        },
      },
    })
    expectReject(
      state,
      playerCommand(state, 'A3', { type: 'VOLUNTEER' }),
      NOW + 1,
      'DECLARATION_NOT_ELIGIBLE',
    )
  })

  it('returns RANDOMNESS_EXHAUSTED when teammate-selection timeout has an empty tape', () => {
    const state = teammateState()
    const expires =
      state.phase.kind === 'teammate_selection'
        ? state.phase.deadline.expiresAtMs
        : 0
    const result = applyAction(state, timeoutCommand(state), {
      nowMs: expires,
      randomWords: [],
    })
    expect(result).toMatchObject({
      ok: false,
      error: { code: 'RANDOMNESS_EXHAUSTED' },
    })
  })

  it('reports no deadline and a finished game after a team reaches five', () => {
    const finished = finishedState()
    expect(isGameFinished(finished)).toBe(true)
    expect(getCurrentDeadline(finished)).toBeNull()
    expect(isGameFinished(questionState())).toBe(false)
  })
})
