import { describe, expect, it } from 'vitest'
import type { PlayerAction } from '../../src/types.ts'
import {
  commandForPhase,
  expectReject,
  NOW,
  phaseStates,
  sampleAction,
  legalAssignment,
} from '../support/fixtures.ts'
import { applyOk } from '../support/fixtures.ts'
import { playerCommand, timeoutCommand } from '../support/harness.ts'

const ACTIONS = [
  'REQUEST_CARD',
  'START_DECLARATION',
  'SELECT_SET',
  'SUBMIT_DECLARATION',
  'SELECT_TEAMMATE',
  'INITIATE_ENDGAME_VOTE',
  'VOLUNTEER',
  'CAST_VOTE',
  'TIMER_EXPIRED',
] as const

const ALLOWED: Record<string, readonly string[]> = {
  question: ['REQUEST_CARD', 'START_DECLARATION', 'TIMER_EXPIRED'],
  set_selection: ['SELECT_SET', 'TIMER_EXPIRED'],
  assignment_normal: ['SUBMIT_DECLARATION', 'TIMER_EXPIRED'],
  assignment_endgame: ['SUBMIT_DECLARATION', 'TIMER_EXPIRED'],
  teammate_selection: ['SELECT_TEAMMATE'],
  turn_vote: ['CAST_VOTE', 'TIMER_EXPIRED'],
  endgame_idle: ['INITIATE_ENDGAME_VOTE'],
  endgame_vote: ['VOLUNTEER', 'CAST_VOTE', 'TIMER_EXPIRED'],
  finished: [],
}

describe('R15 81-cell state-action matrix', () => {
  it('allows 16 cells and rejects the other 65 without changing state', () => {
    const states = phaseStates()
    let allowed = 0
    let rejected = 0
    for (const [phaseName, state] of Object.entries(states)) {
      for (const actionType of ACTIONS) {
        const isAllowed = ALLOWED[phaseName].includes(actionType)
        const actor =
          actionType === 'TIMER_EXPIRED'
            ? 'system'
            : phaseName === 'turn_vote'
              ? 'B1'
              : phaseName.startsWith('endgame')
                ? 'A1'
                : phaseName === 'teammate_selection'
                  ? 'A1'
                  : 'A1'
        if (!isAllowed) {
          const command = commandForPhase(
            state,
            actor === 'system' ? 'A1' : actor,
            sampleAction(actionType) as
              PlayerAction | { type: 'TIMER_EXPIRED' },
          )
          const code =
            phaseName === 'finished' ? 'GAME_FINISHED' : 'INVALID_PHASE'
          const timedOutUntimed =
            actionType === 'TIMER_EXPIRED' &&
            (phaseName === 'teammate_selection' || phaseName === 'endgame_idle')
          expectReject(
            state,
            actionType === 'TIMER_EXPIRED' ? timeoutCommand(state) : command,
            NOW + 1,
            phaseName === 'finished'
              ? 'GAME_FINISHED'
              : timedOutUntimed
                ? 'INVALID_PHASE'
                : code,
          )
          rejected += 1
          continue
        }
        allowed += 1
        if (actionType === 'TIMER_EXPIRED') {
          const expires =
            state.phase.kind === 'question' ||
            state.phase.kind === 'set_selection' ||
            state.phase.kind === 'assignment'
              ? state.phase.deadline.expiresAtMs
              : state.phase.kind === 'turn_vote' ||
                  state.phase.kind === 'endgame_vote'
                ? state.phase.vote.deadline.expiresAtMs
                : NOW
          applyOk(
            state,
            timeoutCommand(state),
            expires,
            phaseName === 'turn_vote' || phaseName === 'endgame_vote'
              ? [1]
              : [],
          )
        } else if (actionType === 'SUBMIT_DECLARATION') {
          applyOk(
            state,
            playerCommand(state, 'A1', {
              type: 'SUBMIT_DECLARATION',
              assignments: legalAssignment(state, 'A1', 1),
            }),
            NOW + 1,
          )
        } else if (actionType === 'CAST_VOTE') {
          const candidate = phaseName === 'turn_vote' ? 'B1' : 'A1'
          if (phaseName === 'endgame_vote') {
            const volunteered = applyOk(
              state,
              playerCommand(state, 'A1', { type: 'VOLUNTEER' }),
              NOW + 1,
            )
            applyOk(
              volunteered,
              playerCommand(volunteered, 'A1', {
                type: 'CAST_VOTE',
                candidateId: 'A1',
              }),
              NOW + 2,
            )
          } else {
            applyOk(
              state,
              playerCommand(state, 'B1', {
                type: 'CAST_VOTE',
                candidateId: candidate,
              }),
              NOW + 1,
            )
          }
        } else if (actionType === 'VOLUNTEER') {
          applyOk(
            state,
            playerCommand(state, 'A1', { type: 'VOLUNTEER' }),
            NOW + 1,
          )
        } else {
          applyOk(
            state,
            playerCommand(
              state,
              actor,
              sampleAction(actionType) as PlayerAction,
            ),
            NOW + 1,
          )
        }
      }
    }
    expect(allowed).toBe(16)
    expect(rejected).toBe(65)
  })
})
