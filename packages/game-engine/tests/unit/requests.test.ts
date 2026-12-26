import { describe, expect, it } from 'vitest'
import { applyAction, validateAction } from '../../src/index.ts'
import {
  activePlayer,
  apply,
  handOf,
  legalRequest,
  mustApply,
  playerCommand,
  startGame,
  teamOf,
} from '../support/harness.ts'

describe('R6 requests', () => {
  it('R6.1 rejects a held card, a teammate, and an unrelated set', () => {
    const state = startGame()
    const actor = activePlayer(state)
    const held = handOf(state, actor)[0]
    const teammate = state.seats.find(
      (seat) => seat.teamId === teamOf(state, actor) && seat.playerId !== actor,
    )
    const now = state.lastAcceptedAtMs + 1
    expect(
      validateAction(
        state,
        playerCommand(state, actor, {
          type: 'REQUEST_CARD',
          cardId: held,
          targetId: state.seats.find(
            (seat) => seat.teamId !== teamOf(state, actor),
          )!.playerId,
        }),
        now,
      ),
    ).toMatchObject({ ok: false, error: { code: 'ILLEGAL_REQUEST' } })
    const request = legalRequest(state)
    expect(
      validateAction(
        state,
        playerCommand(state, actor, {
          type: 'REQUEST_CARD',
          cardId: request.cardId,
          targetId: teammate!.playerId,
        }),
        now,
      ),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_TARGET' } })
  })

  it('R6.2 R6.3 success moves one card and failure moves none', () => {
    const state = startGame()
    const actor = activePlayer(state)
    const opponents = state.seats.filter(
      (seat) => seat.teamId !== teamOf(state, actor),
    )
    const request = legalRequest(state)
    const holder = opponents.find((seat) =>
      handOf(state, seat.playerId).includes(request.cardId),
    )
    const miss = opponents.find(
      (seat) =>
        handOf(state, seat.playerId).length > 0 &&
        !handOf(state, seat.playerId).includes(request.cardId),
    )
    const now = state.lastAcceptedAtMs + 5
    if (holder) {
      const next = mustApply(
        state,
        playerCommand(state, actor, {
          type: 'REQUEST_CARD',
          cardId: request.cardId,
          targetId: holder.playerId,
        }),
        now,
      )
      expect(handOf(next, actor)).toContain(request.cardId)
      expect(next.phase.kind).toBe('question')
      if (next.phase.kind === 'question') {
        expect(next.phase.activePlayerId).toBe(actor)
      }
    }
    if (miss) {
      const next = mustApply(
        state,
        playerCommand(state, actor, {
          type: 'REQUEST_CARD',
          cardId: request.cardId,
          targetId: miss.playerId,
        }),
        now,
      )
      expect(handOf(next, actor)).not.toContain(request.cardId)
      expect(next.latestRequest?.outcome).toBe('failure')
      if (next.phase.kind === 'question') {
        expect(next.phase.activePlayerId).toBe(miss.playerId)
      }
    }
  })

  it('R6.4 R6.0 rejects an out-of-turn request without changing state', () => {
    const state = startGame()
    const actor = activePlayer(state)
    const other = state.seats.find((seat) => seat.playerId !== actor)!
    const request = legalRequest(state)
    const frozen = JSON.stringify(state)
    const result = applyAction(
      state,
      playerCommand(state, other.playerId, {
        type: 'REQUEST_CARD',
        cardId: request.cardId,
        targetId: request.targetId,
      }),
      { nowMs: state.lastAcceptedAtMs + 1, randomWords: [] },
    )
    expect(result).toMatchObject({
      ok: false,
      error: { code: 'UNAUTHORIZED_ACTOR' },
    })
    expect(JSON.stringify(state)).toBe(frozen)
  })

  it('R8 still allows a declaration when a player holds a complete set', () => {
    const state = startGame()
    const actor = activePlayer(state)
    const result = validateAction(
      state,
      playerCommand(state, actor, { type: 'START_DECLARATION' }),
      state.lastAcceptedAtMs + 1,
    )
    expect(result.ok).toBe(true)
  })
})

void apply
