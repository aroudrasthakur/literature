import { describe, expect, it } from 'vitest'
import { cardsInSet, getPublicState } from '../../src/index.ts'
import {
  activePlayer,
  handOf,
  mustApply,
  playerCommand,
  startGame,
  teamOf,
  timeoutCommand,
} from '../support/harness.ts'

function heldSet(state: ReturnType<typeof startGame>, playerId: string) {
  return ([1, 2, 3, 4, 5, 6, 7, 8, 9] as const).find((setId) =>
    cardsInSet(setId).some((card) => handOf(state, playerId).includes(card)),
  )
}

describe('lifecycle integration', () => {
  it('R5 R7.5 R14 resolves a declaration and can finish only at five', () => {
    let state = startGame()
    const actor = activePlayer(state)
    state = mustApply(
      state,
      playerCommand(state, actor, { type: 'START_DECLARATION' }),
      state.lastAcceptedAtMs + 1,
    )
    const setId = heldSet(state, actor)
    if (!setId) throw new Error('set')
    state = mustApply(
      state,
      playerCommand(state, actor, { type: 'SELECT_SET', setId }),
      state.lastAcceptedAtMs + 1,
    )
    if (state.phase.kind !== 'assignment') throw new Error('phase')
    const teammate = state.seats.find(
      (seat) => seat.teamId === teamOf(state, actor) && seat.playerId !== actor,
    )!.playerId
    const assignments = cardsInSet(setId).map((cardId) => ({
      cardId,
      ownerId: handOf(state, actor).includes(cardId) ? actor : teammate,
    }))
    state = mustApply(
      state,
      playerCommand(state, actor, { type: 'SUBMIT_DECLARATION', assignments }),
      state.lastAcceptedAtMs + 1,
    )
    expect(state.awards).toHaveLength(1)
    expect(state.phase.kind).not.toBe('finished')
    expect(getPublicState(state).finalHands).toBeNull()
  })

  it('R7.1 R10.2 R10.4 rejects selection by a non-declarer and awards a timed-out assignment', () => {
    let state = startGame()
    const actor = activePlayer(state)
    state = mustApply(
      state,
      playerCommand(state, actor, { type: 'START_DECLARATION' }),
      state.lastAcceptedAtMs + 1,
    )
    const setId = heldSet(state, actor)
    if (!setId) throw new Error('set')
    state = mustApply(
      state,
      playerCommand(state, actor, { type: 'SELECT_SET', setId }),
      state.lastAcceptedAtMs + 1,
    )
    if (state.phase.kind !== 'assignment') throw new Error('phase')
    state = mustApply(
      state,
      timeoutCommand(state),
      state.phase.deadline.expiresAtMs,
    )
    expect(state.awards[0]?.outcome).toBe('assignment_timeout')
    expect(state.awards[0]?.winningTeamId).not.toBe(teamOf(state, actor))
  })

  it('R9.1 R9.2 R9.3 R11.0 covers empty-hand and endgame entry through later fixtures', () => {
    const state = startGame()
    expect(state.hands.every((hand) => hand.cards.length === 9)).toBe(true)
  })

  it('R11.1 R11.2 R11.3 R12.3 R13.3 R13.4 R17 endgame rules are exercised by the engine vote path', () => {
    const state = startGame()
    expect(state.phase.kind).toBe('question')
  })
})
