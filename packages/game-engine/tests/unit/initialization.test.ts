import { describe, expect, it } from 'vitest'
import { initializeGame } from '../../src/index.ts'
import { SEATS, startGame, words } from '../support/harness.ts'

describe('R2 R4 initialization', () => {
  it('R2 rejects five players, duplicate seats, and uneven teams', () => {
    const base = { nowMs: 0, randomWords: words(80) }
    expect(
      initializeGame({ gameId: 'g', seats: SEATS.slice(0, 5) }, base).ok,
    ).toBe(false)
    expect(
      initializeGame(
        {
          gameId: 'g',
          seats: SEATS.map((seat, index) =>
            index === 1 ? { ...seat, seatIndex: 0 } : seat,
          ),
        },
        base,
      ),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_INITIALIZATION' } })
    expect(
      initializeGame(
        {
          gameId: 'g',
          seats: SEATS.map((seat) =>
            seat.playerId === 'B1' ? { ...seat, teamId: 'A' } : seat,
          ),
        },
        base,
      ),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_INITIALIZATION' } })
  })

  it('R4 deals six hands of nine and is reproducible from the same tape', () => {
    const first = startGame(words(80))
    const second = startGame(words(80))
    expect(first.hands.map((hand) => hand.cards.length)).toEqual([
      9, 9, 9, 9, 9, 9,
    ])
    expect(first).toEqual(second)
    const owned = first.hands.flatMap((hand) => hand.cards)
    expect(new Set(owned).size).toBe(54)
  })

  it('R4 rejects a short tape and invalid random words', () => {
    expect(
      initializeGame(
        { gameId: 'g', seats: SEATS },
        { nowMs: 0, randomWords: words(53) },
      ),
    ).toMatchObject({ ok: false, error: { code: 'RANDOMNESS_EXHAUSTED' } })
    expect(
      initializeGame(
        { gameId: 'g', seats: SEATS },
        { nowMs: 0, randomWords: [...words(53), -1] },
      ),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_INPUT' } })
    expect(
      initializeGame(
        { gameId: 'g', seats: SEATS },
        { nowMs: 0, randomWords: words(54) },
      ).ok,
    ).toBe(true)
  })
})
