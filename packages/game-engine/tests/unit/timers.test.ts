import { describe, expect, it } from 'vitest'
import { getCurrentDeadline } from '../../src/index.ts'
import {
  applyOk,
  assignmentState,
  endgameVoteState,
  expectReject,
  questionState,
  legalAssignment,
  remainingTeamHands,
  selectionState,
  teammateState,
  turnVoteState,
} from '../support/fixtures.ts'
import { playerCommand, timeoutCommand } from '../support/harness.ts'

const OFFSETS = [-1, 0, 1, 3_600_000] as const

describe('R10 timer boundaries', () => {
  it('R10.1 R10.5 question player actions expire at the deadline and timeouts wait until then', () => {
    const state = questionState()
    const expires = 35_000
    for (const offset of OFFSETS) {
      const now = expires + offset
      if (offset < 0) {
        expect(
          applyOk(
            state,
            playerCommand(state, 'A1', { type: 'START_DECLARATION' }),
            now,
          ).phase.kind,
        ).toBe('set_selection')
        expectReject(state, timeoutCommand(state), now, 'DEADLINE_NOT_REACHED')
      } else {
        expectReject(
          state,
          playerCommand(state, 'A1', { type: 'START_DECLARATION' }),
          now,
          'DEADLINE_EXPIRED',
        )
        expect(applyOk(state, timeoutCommand(state), now).phase.kind).toBe(
          'turn_vote',
        )
      }
    }
  })

  it('R10.3 selection boundaries and cancellation arithmetic', () => {
    const selection = selectionState(22_000)
    expect(
      applyOk(
        selection,
        playerCommand(selection, 'A1', { type: 'SELECT_SET', setId: 1 }),
        5_000 + 9_999,
      ).phase.kind,
    ).toBe('assignment')
    expectReject(
      selection,
      playerCommand(selection, 'A1', { type: 'SELECT_SET', setId: 1 }),
      15_000,
      'DEADLINE_EXPIRED',
    )
    const resumed = applyOk(selection, timeoutCommand(selection), 15_000)
    expect(resumed.phase.kind).toBe('question')
    if (resumed.phase.kind === 'question') {
      expect(
        resumed.phase.deadline.expiresAtMs - resumed.phase.deadline.startsAtMs,
      ).toBe(12_000)
    }
    const delayed = applyOk(
      selection,
      timeoutCommand(selection),
      15_000 + 3_600_000,
    )
    if (delayed.phase.kind === 'question') {
      expect(delayed.phase.deadline.startsAtMs).toBe(15_000 + 3_600_000)
      expect(
        delayed.phase.deadline.expiresAtMs - delayed.phase.deadline.startsAtMs,
      ).toBe(12_000)
    }
    for (const saved of [10_000, 9_999, 6_000, 1]) {
      const timed = selectionState(saved)
      expect(applyOk(timed, timeoutCommand(timed), 15_000).phase.kind).toBe(
        'turn_vote',
      )
    }
    const tiny = selectionState(10_001)
    const tinyResume = applyOk(tiny, timeoutCommand(tiny), 15_000)
    if (tinyResume.phase.kind === 'question') {
      expect(
        tinyResume.phase.deadline.expiresAtMs -
          tinyResume.phase.deadline.startsAtMs,
      ).toBe(1)
    }
    const oneMs = selectionState(1)
    expect(
      applyOk(
        oneMs,
        playerCommand(oneMs, 'A1', { type: 'SELECT_SET', setId: 1 }),
        5_000 + 9_999,
      ).phase.kind,
    ).toBe('assignment')
  })

  it('R10.4 assignment and voting rounds use the same four offsets in both modes', () => {
    const cases = [
      assignmentState('normal'),
      assignmentState('endgame', remainingTeamHands()),
      turnVoteState(1),
      turnVoteState(2),
      turnVoteState(3),
      endgameVoteState(1, ['A1']),
      endgameVoteState(3, ['A1']),
    ]
    for (const state of cases) {
      const expires = getCurrentDeadline(state)!.expiresAtMs
      for (const offset of OFFSETS) {
        const now = expires + offset
        if (state.phase.kind === 'assignment') {
          const command = playerCommand(state, 'A1', {
            type: 'SUBMIT_DECLARATION',
            assignments: legalAssignment(state, 'A1', 1),
          })
          if (offset < 0) {
            expect(applyOk(state, command, now).awards).toHaveLength(1)
            expectReject(
              state,
              timeoutCommand(state),
              now,
              'DEADLINE_NOT_REACHED',
            )
          } else {
            expectReject(state, command, now, 'DEADLINE_EXPIRED')
            expect(
              applyOk(state, timeoutCommand(state), now).awards,
            ).toHaveLength(1)
          }
        } else if (offset < 0) {
          expectReject(
            state,
            timeoutCommand(state),
            now,
            'DEADLINE_NOT_REACHED',
          )
        } else {
          applyOk(
            state,
            timeoutCommand(state),
            now,
            state.phase.kind === 'turn_vote' && state.phase.vote.round === 3
              ? [1]
              : state.phase.kind === 'endgame_vote' &&
                  state.phase.vote.round === 3
                ? [1]
                : [],
          )
        }
      }
    }
  })

  it('R9.2 teammate selection expires into a random eligible teammate', () => {
    const teammate = teammateState()
    const expires = getCurrentDeadline(teammate)!.expiresAtMs
    expectReject(
      teammate,
      timeoutCommand(teammate),
      expires - 1,
      'DEADLINE_NOT_REACHED',
    )
    const timedOut = applyOk(teammate, timeoutCommand(teammate), expires, [0])
    expect(timedOut.phase.kind).toBe('question')
    expect(timedOut.currentPublicEvent).toMatchObject({
      kind: 'teammate_selected',
      method: 'random',
    })
  })

  it('R18 leaves authentication, disconnects, and rematches outside engine state', () => {
    const state = questionState()
    expect('connected' in state).toBe(false)
    expect('accountId' in state).toBe(false)
    expect(state.phase.kind).toBe('question')
  })
})
