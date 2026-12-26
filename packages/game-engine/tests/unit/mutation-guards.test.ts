import { describe, expect, it } from 'vitest'
import { initializeGame } from '../../src/index.ts'
import {
  getLegalActions,
  getPlayerObservation,
} from '../../src/observations.ts'
import { isRandomWord, RandomTape } from '../../src/randomness.ts'
import { isGameTime } from '../../src/time.ts'
import { applyAction } from '../../src/transition.ts'
import { selectPublicEvent } from '../../src/events.ts'
import { NOW, questionState } from '../support/fixtures.ts'
import { playerCommand, SEATS, words } from '../support/harness.ts'

describe('critical guard and boundary checks', () => {
  it('rejects empty player ids, out-of-range seat indexes, and invalid clocks', () => {
    const ctx = { nowMs: 0, randomWords: words(80) }
    expect(
      initializeGame(
        {
          gameId: 'g',
          seats: SEATS.map((seat) =>
            seat.playerId === 'A1' ? { ...seat, playerId: '' } : seat,
          ),
        },
        ctx,
      ),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_INITIALIZATION' } })
    expect(
      initializeGame(
        {
          gameId: 'g',
          seats: SEATS.map((seat) =>
            seat.seatIndex === 0
              ? { ...seat, seatIndex: 6 as typeof seat.seatIndex }
              : seat,
          ),
        },
        ctx,
      ),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_INITIALIZATION' } })
    expect(initializeGame({ gameId: '', seats: SEATS }, ctx)).toMatchObject({
      ok: false,
      error: { code: 'INVALID_INPUT' },
    })
    expect(
      initializeGame(
        { gameId: 'g', seats: SEATS },
        { nowMs: -1, randomWords: words(80) },
      ),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_TIME' } })
  })

  it('rejects exhausted initialization randomness', () => {
    expect(
      initializeGame(
        { gameId: 'g', seats: SEATS },
        { nowMs: 0, randomWords: words(10) },
      ),
    ).toMatchObject({ ok: false, error: { code: 'RANDOMNESS_EXHAUSTED' } })
  })

  it('treats only safe non-negative integer times as game time', () => {
    expect(isGameTime(0)).toBe(true)
    expect(isGameTime(Number.MAX_SAFE_INTEGER - 60_000)).toBe(true)
    expect(isGameTime(-1)).toBe(false)
    expect(isGameTime(1.5)).toBe(false)
    expect(isGameTime(Number.MAX_SAFE_INTEGER - 59_999)).toBe(false)
    expect(isGameTime('0')).toBe(false)
    expect(isGameTime(Number.NaN)).toBe(false)
  })

  it('accepts uint32 random words and rejects values outside that range', () => {
    expect(isRandomWord(0)).toBe(true)
    expect(isRandomWord(0xffff_ffff)).toBe(true)
    expect(isRandomWord(-1)).toBe(false)
    expect(isRandomWord(0x1_0000_0000)).toBe(false)
    expect(isRandomWord(1.5)).toBe(false)
  })

  it('returns zero without consuming entropy when the random bound is one', () => {
    const tape = new RandomTape([])
    expect(tape.draw(1)).toBe(0)
    expect(tape.consumed()).toBe(0)
  })

  it('throws for unknown legal-action players and invalid random bounds', () => {
    expect(() => getLegalActions(questionState(), 'Z9', NOW + 1)).toThrow(
      /Unknown player/,
    )
    expect(() => getPlayerObservation(questionState(), 'Z9', NOW + 1)).toThrow(
      /Unknown player/,
    )
    expect(() => new RandomTape([1]).draw(0)).toThrow(/Invalid random bound/)
    expect(() => new RandomTape([1]).draw(1.5)).toThrow(/Invalid random bound/)
  })

  it('rejects applyAction when the trusted context is missing or timed', () => {
    const state = questionState()
    expect(
      applyAction(
        state,
        playerCommand(state, 'A1', { type: 'START_DECLARATION' }),
        undefined as never,
      ),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_TIME' } })
    expect(
      applyAction(
        state,
        playerCommand(state, 'A1', { type: 'START_DECLARATION' }),
        { nowMs: NOW + 1, randomWords: ['x'] as never },
      ),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_INPUT' } })
  })

  it('selects teammate_selected ahead of a later turn start', () => {
    expect(
      selectPublicEvent([
        {
          type: 'TEAMMATE_SELECTED',
          teammateId: 'A2',
          method: 'random',
        },
        {
          type: 'TURN_STARTED',
          activePlayerId: 'A2',
          deadline: { startsAtMs: 1, expiresAtMs: 30_001 },
        },
      ]),
    ).toEqual({
      kind: 'teammate_selected',
      teammateId: 'A2',
      method: 'random',
    })
  })

  it('selects teammate_selection_required when that event is present', () => {
    expect(
      selectPublicEvent([
        {
          type: 'TEAMMATE_SELECTION_REQUIRED',
          outgoingPlayerId: 'A1',
        },
      ]),
    ).toEqual({
      kind: 'teammate_selection_required',
      outgoingPlayerId: 'A1',
    })
  })
})
