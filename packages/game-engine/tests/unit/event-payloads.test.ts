import { describe, expect, it } from 'vitest'
import { applyAction, initializeGame } from '../../src/index.ts'
import { selectPublicEvent } from '../../src/events.ts'
import {
  assignmentState,
  endgameIdleState,
  legalAssignment,
  NOW,
  questionState,
  teammateState,
  turnVoteState,
} from '../support/fixtures.ts'
import {
  playerCommand,
  SEATS,
  timeoutCommand,
  words,
} from '../support/harness.ts'

describe('initialization and transition event payloads', () => {
  it('records exact initialization events and deals the same game from reversed seats', () => {
    const tape = words(80)
    const ordered = initializeGame(
      { gameId: 'g', seats: SEATS },
      { nowMs: 1_000, randomWords: tape },
    )
    const reversed = initializeGame(
      { gameId: 'g', seats: SEATS.slice().reverse() },
      { nowMs: 1_000, randomWords: tape },
    )
    expect(ordered.ok).toBe(true)
    expect(reversed.ok).toBe(true)
    if (!ordered.ok || !reversed.ok) return
    expect(reversed.state).toEqual(ordered.state)
    expect(ordered.events[0]).toMatchObject({
      type: 'GAME_INITIALIZED',
      gameId: 'g',
    })
    expect(ordered.events[1]).toMatchObject({ type: 'TURN_STARTED' })
    expect(ordered.state.currentPublicEvent).toMatchObject({
      kind: 'turn_started',
    })
    expect(ordered.state.seats.map((seat) => seat.seatIndex)).toEqual([
      0, 1, 2, 3, 4, 5,
    ])
  })

  it('emits exact request, declaration, teammate, and vote events', () => {
    const question = questionState()
    const requested = applyAction(
      question,
      playerCommand(question, 'A1', {
        type: 'REQUEST_CARD',
        cardId: 'S:3',
        targetId: 'B1',
      }),
      { nowMs: NOW + 1, randomWords: [] },
    )
    expect(requested.ok).toBe(true)
    if (!requested.ok) return
    expect(requested.events[0]).toEqual({
      type: 'CARD_REQUEST_RESOLVED',
      requesterId: 'A1',
      targetId: 'B1',
      cardId: 'S:3',
      outcome: 'success',
    })
    expect(requested.state.currentPublicEvent).toMatchObject({
      kind: 'turn_started',
      activePlayerId: 'A1',
    })

    const assignment = assignmentState()
    const declared = applyAction(
      assignment,
      playerCommand(assignment, 'A1', {
        type: 'SUBMIT_DECLARATION',
        assignments: legalAssignment(assignment, 'A1', 1),
      }),
      { nowMs: NOW + 1, randomWords: [] },
    )
    expect(declared.ok).toBe(true)
    if (!declared.ok) return
    expect(declared.events.map((event) => event.type)).toEqual([
      'DECLARATION_RESOLVED',
      'SET_AWARDED',
      'SCORE_UPDATED',
      'TURN_STARTED',
    ])
    expect(declared.state.currentPublicEvent).toEqual({
      kind: 'declaration_result',
      declarerId: 'A1',
      setId: 1,
      outcome: 'incorrect',
      winningTeamId: 'B',
    })

    const pending = teammateState()
    const selected = applyAction(
      pending,
      playerCommand(pending, 'A1', {
        type: 'SELECT_TEAMMATE',
        teammateId: 'A2',
      }),
      { nowMs: NOW + 1, randomWords: [] },
    )
    expect(selected.ok).toBe(true)
    if (!selected.ok) return
    expect(selected.events[0]).toEqual({
      type: 'TEAMMATE_SELECTED',
      teammateId: 'A2',
      method: 'choice',
    })

    const timedOut = applyAction(question, timeoutCommand(question), {
      nowMs: 35_000,
      randomWords: [],
    })
    expect(timedOut.ok).toBe(true)
    if (!timedOut.ok) return
    expect(timedOut.events.map((event) => event.type)).toEqual([
      'QUESTION_TIMED_OUT',
      'VOTE_ROUND_STARTED',
    ])
    expect(timedOut.state.currentPublicEvent).toMatchObject({
      kind: 'voting_status',
      purpose: 'turn',
      round: 1,
    })

    const idle = endgameIdleState()
    const initiated = applyAction(
      idle,
      playerCommand(idle, 'A1', { type: 'INITIATE_ENDGAME_VOTE', setId: 1 }),
      { nowMs: NOW + 1, randomWords: [] },
    )
    expect(initiated.ok).toBe(true)
    if (!initiated.ok) return
    expect(initiated.events[0]).toEqual({
      type: 'SET_LOCKED',
      setId: 1,
      mode: 'endgame',
    })
  })

  it('selects a turn event only when TURN_STARTED is present', () => {
    expect(selectPublicEvent([])).toBeNull()
    expect(
      selectPublicEvent([
        {
          type: 'TURN_STARTED',
          activePlayerId: 'B2',
          deadline: { startsAtMs: 1, expiresAtMs: 30_001 },
        },
      ]),
    ).toEqual({
      kind: 'turn_started',
      activePlayerId: 'B2',
      expiresAtMs: 30_001,
    })
    const vote = turnVoteState()
    const cast = applyAction(
      vote,
      playerCommand(vote, 'B1', { type: 'CAST_VOTE', candidateId: 'B1' }),
      { nowMs: NOW + 1, randomWords: [] },
    )
    expect(cast.ok).toBe(true)
    if (!cast.ok) return
    expect(cast.events[0]).toEqual({
      type: 'VOTE_CAST',
      voterId: 'B1',
      candidateId: 'B1',
      round: 1,
    })
  })
})
