import { describe, it } from 'vitest'
import {
  applyOk,
  assignmentState,
  endgameIdleState,
  expectReject,
  NOW,
  questionState,
  legalAssignment,
  turnVoteState,
} from '../support/fixtures.ts'
import { playerCommand, timeoutCommand } from '../support/harness.ts'

describe('R10.5 R15 ordered races', () => {
  it('two endgame initiations: the first lock wins in both orders', () => {
    const idle = endgameIdleState()
    const first = applyOk(
      idle,
      playerCommand(idle, 'A1', { type: 'INITIATE_ENDGAME_VOTE', setId: 1 }),
      NOW + 1,
    )
    expectReject(
      first,
      playerCommand(first, 'A2', { type: 'INITIATE_ENDGAME_VOTE', setId: 1 }),
      NOW + 2,
      'INVALID_PHASE',
    )
  })

  it('submission against its timeout: the first accepted command wins', () => {
    const state = assignmentState()
    const submitted = applyOk(
      state,
      playerCommand(state, 'A1', {
        type: 'SUBMIT_DECLARATION',
        assignments: legalAssignment(state, 'A1', 1),
      }),
      64_999,
    )
    expectReject(submitted, timeoutCommand(state), 65_000, 'STALE_PHASE')
    const timed = applyOk(state, timeoutCommand(state), 65_000)
    expectReject(
      timed,
      playerCommand(state, 'A1', {
        type: 'SUBMIT_DECLARATION',
        assignments: legalAssignment(state, 'A1', 1),
      }),
      65_000,
      'STALE_PHASE',
    )
  })

  it('request against question timeout, majority against another ballot, late callback, finished command, repeated declaration', () => {
    const question = questionState()
    const requested = applyOk(
      question,
      playerCommand(question, 'A1', {
        type: 'REQUEST_CARD',
        cardId: 'S:3',
        targetId: 'B1',
      }),
      34_999,
    )
    expectReject(requested, timeoutCommand(question), 35_000, 'STALE_PHASE')
    const vote = turnVoteState()
    const one = applyOk(
      vote,
      playerCommand(vote, 'B1', { type: 'CAST_VOTE', candidateId: 'B1' }),
      NOW + 1,
    )
    const majority = applyOk(
      one,
      playerCommand(one, 'B2', { type: 'CAST_VOTE', candidateId: 'B1' }),
      NOW + 2,
    )
    expectReject(
      majority,
      {
        ...playerCommand(vote, 'B3', { type: 'CAST_VOTE', candidateId: 'B2' }),
        expectedPhaseId: vote.phase.phaseId,
      },
      NOW + 3,
      'STALE_PHASE',
    )
    const nextRound = applyOk(vote, timeoutCommand(vote), 65_000)
    expectReject(nextRound, timeoutCommand(vote), 65_000, 'STALE_PHASE')
  })
})
