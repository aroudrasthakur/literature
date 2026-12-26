import { describe, expect, it } from 'vitest'
import { cardsInSet } from '../../src/catalog.ts'
import { applyAction } from '../../src/index.ts'
import type { CardId, PlayerId } from '../../src/types.ts'
import {
  applyOk,
  assignmentState,
  awardsFor,
  endgameIdleState,
  endgameVoteState,
  expectReject,
  legalAssignment,
  NOW,
  PLAYERS,
  questionState,
  selectionState,
  teammateState,
  trueAssignment,
} from '../support/fixtures.ts'
import { playerCommand, timeoutCommand } from '../support/harness.ts'
import { buildState, partition } from '../support/states.ts'

function fourPointAssignment() {
  const awards = awardsFor('A', [1, 2, 3, 4], 'A1')
  const remaining: CardId[] = []
  for (const setId of [5, 6, 7, 8, 9] as const) {
    remaining.push(...cardsInSet(setId))
  }
  const owners = {} as Record<CardId, PlayerId>
  const holders: PlayerId[] = ['A1', 'A2', 'A3']
  remaining.forEach((card, index) => {
    owners[card] = holders[index % 3]
  })
  return buildState({
    hands: partition(owners),
    awards,
    phase: {
      kind: 'assignment',
      phaseId: 4,
      mode: 'normal',
      declarerId: 'A1',
      setId: 5,
      deadline: { startsAtMs: NOW, expiresAtMs: NOW + 60_000 },
    },
    nowMs: NOW,
  })
}

describe('R13.1 A1 currentPublicEvent', () => {
  it('publishes declaration results ahead of the next turn', () => {
    const assignment = assignmentState()
    const resolved = applyOk(
      assignment,
      playerCommand(assignment, 'A1', {
        type: 'SUBMIT_DECLARATION',
        assignments: legalAssignment(assignment, 'A1', 1),
      }),
      NOW + 1,
    )
    expect(resolved.currentPublicEvent).toMatchObject({
      kind: 'declaration_result',
      setId: 1,
    })
  })

  it('publishes selection, lock, assignment, teammate, vote, and turn events', () => {
    const question = questionState()
    const opened = applyOk(
      question,
      playerCommand(question, 'A1', { type: 'START_DECLARATION' }),
      NOW + 1,
    )
    expect(opened.currentPublicEvent).toMatchObject({
      kind: 'selection_opened',
    })
    const locked = applyOk(
      opened,
      playerCommand(opened, 'A1', { type: 'SELECT_SET', setId: 1 }),
      NOW + 2,
    )
    expect(locked.currentPublicEvent).toMatchObject({
      kind: 'assignment_started',
      setId: 1,
    })
    const selection = selectionState(22_000)
    const cancelled = applyOk(selection, timeoutCommand(selection), 15_000)
    expect(cancelled.currentPublicEvent).toMatchObject({
      kind: 'selection_cancelled',
      remainingQuestionMs: 12_000,
    })
    const pending = teammateState()
    const teammate = applyOk(
      pending,
      playerCommand(pending, 'A1', {
        type: 'SELECT_TEAMMATE',
        teammateId: 'A2',
      }),
      NOW + 1,
    )
    expect(teammate.currentPublicEvent).toMatchObject({
      kind: 'teammate_selected',
      teammateId: 'A2',
      method: 'choice',
    })
    const vote = applyOk(question, timeoutCommand(question), 35_000)
    expect(vote.currentPublicEvent).toMatchObject({
      kind: 'voting_status',
      purpose: 'turn',
      round: 1,
    })
    const idle = endgameIdleState()
    const initiated = applyOk(
      idle,
      playerCommand(idle, 'A1', {
        type: 'INITIATE_ENDGAME_VOTE',
        setId: 1,
      }),
      NOW + 1,
    )
    expect(initiated.currentPublicEvent).toMatchObject({
      kind: 'set_locked',
      setId: 1,
      mode: 'endgame',
    })
  })

  it('carries the last declaration on game finished', () => {
    const state = fourPointAssignment()
    const resolved = applyOk(
      state,
      playerCommand(state, 'A1', {
        type: 'SUBMIT_DECLARATION',
        assignments: trueAssignment(state, 5),
      }),
      NOW + 1,
    )
    expect(resolved.phase.kind).toBe('finished')
    expect(resolved.currentPublicEvent).toMatchObject({
      kind: 'game_finished',
      winningTeamId: 'A',
      lastDeclaration: { setId: 5 },
    })
  })
})

describe('R4 R6.4 R7.1 trusted context and leftover guards', () => {
  it('rejects invalid clocks and random tapes without changing state', () => {
    const state = questionState()
    const command = playerCommand(state, 'A1', { type: 'START_DECLARATION' })
    expect(
      applyAction(state, command, { nowMs: -1, randomWords: [] }),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_TIME' } })
    expect(
      applyAction(state, command, {
        nowMs: NOW + 1,
        randomWords: [1.5],
      }),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_INPUT' } })
    expect(
      applyAction(state, command, {
        nowMs: NOW - 1,
        randomWords: [],
      }),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_TIME' } })
    expect(
      applyAction(state, command, {
        nowMs: Number.MAX_SAFE_INTEGER,
        randomWords: [],
      }),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_TIME' } })
  })

  it('rejects a resolved-set request, an empty teammate, and a second volunteer', () => {
    const remaining: CardId[] = []
    for (const setId of [2, 3, 4, 5, 6, 7, 8, 9] as const) {
      remaining.push(...cardsInSet(setId))
    }
    const owners = {} as Record<CardId, PlayerId>
    remaining.forEach((card, index) => {
      owners[card] = PLAYERS[index % 6]
    })
    const question = buildState({
      hands: partition(owners),
      awards: awardsFor('B', [1], 'B1'),
      phase: {
        kind: 'question',
        phaseId: 4,
        activePlayerId: 'A1',
        deadline: { startsAtMs: NOW, expiresAtMs: NOW + 30_000 },
      },
      nowMs: NOW,
    })
    expectReject(
      question,
      playerCommand(question, 'A1', {
        type: 'REQUEST_CARD',
        cardId: 'S:3',
        targetId: 'B1',
      }),
      NOW + 1,
      'INVALID_SET',
    )
    const pending = teammateState()
    expectReject(
      pending,
      playerCommand(pending, 'A1', {
        type: 'SELECT_TEAMMATE',
        teammateId: 'A1',
      }),
      NOW + 1,
      'INVALID_TARGET',
    )
    const vote = endgameVoteState(1, ['A1'])
    expectReject(
      vote,
      playerCommand(vote, 'A1', { type: 'VOLUNTEER' }),
      NOW + 1,
      'ALREADY_VOLUNTEERED',
    )
  })
})
