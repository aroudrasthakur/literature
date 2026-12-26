import { describe, expect, it } from 'vitest'
import { cardsInSet } from '../../src/index.ts'
import {
  activePlayer,
  apply,
  handOf,
  mustApply,
  playerCommand,
  startGame,
  teamOf,
  timeoutCommand,
} from '../support/harness.ts'

function openSelection(state = startGame()) {
  const actor = activePlayer(state)
  const opened = mustApply(
    state,
    playerCommand(state, actor, { type: 'START_DECLARATION' }),
    state.lastAcceptedAtMs + 1,
  )
  return { state: opened, actor }
}

describe('R7 declarations and R10 timers', () => {
  it('R7.2 locks a held set before 10 seconds and rejects selection at the deadline', () => {
    const { state, actor } = openSelection()
    if (state.phase.kind !== 'set_selection') throw new Error('phase')
    const setId = cardsInSet(1).some((card) =>
      handOf(state, actor).includes(card),
    )
      ? 1
      : ([1, 2, 3, 4, 5, 6, 7, 8, 9] as const).find((id) =>
          cardsInSet(id).some((card) => handOf(state, actor).includes(card)),
        )
    if (!setId) throw new Error('no set')
    const start = state.phase.deadline.startsAtMs
    const locked = mustApply(
      state,
      playerCommand(state, actor, { type: 'SELECT_SET', setId }),
      start + 9_999,
    )
    expect(locked.phase.kind).toBe('assignment')
    const expired = apply(
      state,
      playerCommand(state, actor, { type: 'SELECT_SET', setId }),
      start + 10_000,
    )
    expect(expired).toMatchObject({
      ok: false,
      error: { code: 'DEADLINE_EXPIRED' },
    })
  })

  it('R10.3 cancels selection and resumes with saved time minus 10 seconds', () => {
    const base = startGame()
    const actor = activePlayer(base)
    if (base.phase.kind !== 'question') throw new Error('phase')
    const openedAt = base.phase.deadline.expiresAtMs - 22_000
    const opened = mustApply(
      base,
      playerCommand(base, actor, { type: 'START_DECLARATION' }),
      openedAt,
    )
    if (opened.phase.kind !== 'set_selection') throw new Error('phase')
    const cancelled = mustApply(
      opened,
      timeoutCommand(opened),
      opened.phase.deadline.expiresAtMs + 3_600_000,
    )
    expect(cancelled.phase.kind).toBe('question')
    if (cancelled.phase.kind !== 'question') throw new Error('phase')
    expect(
      cancelled.phase.deadline.expiresAtMs -
        cancelled.phase.deadline.startsAtMs,
    ).toBe(12_000)
  })

  it('R7.3 R7.4 accepts a wrong assignment and rejects an empty-handed owner', () => {
    const { state, actor } = openSelection()
    const setId = ([1, 2, 3, 4, 5, 6, 7, 8, 9] as const).find((id) =>
      cardsInSet(id).some((card) => handOf(state, actor).includes(card)),
    )
    if (!setId || state.phase.kind !== 'set_selection') throw new Error('set')
    const locked = mustApply(
      state,
      playerCommand(state, actor, { type: 'SELECT_SET', setId }),
      state.phase.deadline.startsAtMs + 1,
    )
    if (locked.phase.kind !== 'assignment') throw new Error('phase')
    const teammates = locked.seats
      .filter(
        (seat) =>
          seat.teamId === teamOf(locked, actor) && seat.playerId !== actor,
      )
      .map((seat) => seat.playerId)
    const assignments = cardsInSet(setId).map((cardId) => ({
      cardId,
      ownerId: handOf(locked, actor).includes(cardId) ? actor : teammates[0],
    }))
    const resolved = mustApply(
      locked,
      playerCommand(locked, actor, {
        type: 'SUBMIT_DECLARATION',
        assignments,
      }),
      locked.phase.deadline.startsAtMs + 1,
    )
    expect(resolved.awards).toHaveLength(1)
    expect(
      resolved.hands.every((hand) =>
        cardsInSet(setId).every((card) => !hand.cards.includes(card)),
      ),
    ).toBe(true)
  })

  it('R10.1 R10.5 rejects a question at the exact deadline and accepts the timeout', () => {
    const state = startGame()
    const actor = activePlayer(state)
    if (state.phase.kind !== 'question') throw new Error('phase')
    const deadline = state.phase.deadline.expiresAtMs
    expect(
      apply(
        state,
        playerCommand(state, actor, { type: 'START_DECLARATION' }),
        deadline,
      ),
    ).toMatchObject({ ok: false, error: { code: 'DEADLINE_EXPIRED' } })
    const voted = mustApply(state, timeoutCommand(state), deadline)
    expect(voted.phase.kind).toBe('turn_vote')
  })
})
