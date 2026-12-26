import { describe, expect, it } from 'vitest'
import { canonicalCardIds, initializeGame } from '../../src/index.ts'
import { SEATS, words } from '../support/harness.ts'

function independentShuffle(tape: readonly number[]): string[] {
  const deck = canonicalCardIds().slice()
  let index = 0
  const draw = (bound: number): number => {
    if (bound === 1) return 0
    const limit = Math.floor(0x1_0000_0000 / bound) * bound
    while (index < tape.length) {
      const word = tape[index]
      index += 1
      if (word < limit) return word % bound
    }
    throw new Error('exhausted')
  }
  for (let position = deck.length - 1; position >= 1; position -= 1) {
    const swapWith = draw(position + 1)
    const current = deck[position]
    deck[position] = deck[swapWith]
    deck[swapWith] = current
  }
  return deck
}

describe('R2 R4 initialization extras', () => {
  it('R2 rejects seven players, duplicate players, non-alternating seats, and unknown teams', () => {
    const ctx = { nowMs: 0, randomWords: words(80) }
    expect(
      initializeGame(
        {
          gameId: 'g',
          seats: [...SEATS, { playerId: 'X', teamId: 'A', seatIndex: 0 }],
        },
        ctx,
      ),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_INITIALIZATION' } })
    expect(
      initializeGame(
        {
          gameId: 'g',
          seats: SEATS.map((seat, index) =>
            index === 2 ? { ...seat, playerId: 'A1' } : seat,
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
            seat.seatIndex === 1 ? { ...seat, teamId: 'A' } : seat,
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
            seat.playerId === 'A1' ? { ...seat, teamId: 'C' as 'A' } : seat,
          ),
        },
        ctx,
      ),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_INITIALIZATION' } })
  })

  it('R4 rejects 2^32, fractions, NaN, and strings on the tape', () => {
    const seats = { gameId: 'g', seats: SEATS }
    for (const bad of [2 ** 32, 1.5, Number.NaN, '1']) {
      expect(
        initializeGame(seats, {
          nowMs: 0,
          randomWords: [...words(53), bad as number],
        }),
      ).toMatchObject({ ok: false, error: { code: 'INVALID_INPUT' } })
    }
  })

  it('R4 pins one exact deal and starter from a golden tape', () => {
    const tape = words(54)
    const shuffled = independentShuffle(tape)
    const starterIndex = tape[53] % 6
    const result = initializeGame(
      { gameId: 'golden', seats: SEATS },
      { nowMs: 0, randomWords: tape },
    )
    expect(result.ok).toBe(true)
    if (!result.ok) return
    const dealt: string[][] = [[], [], [], [], [], []]
    for (let round = 0; round < 9; round += 1) {
      for (let seat = 0; seat < 6; seat += 1) {
        dealt[seat].push(shuffled[round * 6 + seat])
      }
    }
    for (let seat = 0; seat < 6; seat += 1) {
      const expected = dealt[seat].slice().sort((left, right) => {
        return (
          canonicalCardIds().indexOf(left as never) -
          canonicalCardIds().indexOf(right as never)
        )
      })
      expect(result.state.hands[seat].cards).toEqual(expected)
    }
    expect(result.state.phase.kind).toBe('question')
    if (result.state.phase.kind === 'question') {
      expect(result.state.phase.activePlayerId).toBe(
        SEATS[starterIndex].playerId,
      )
    }
    expect(result.state.revision).toBe(0)
    expect(result.state.phase.phaseId).toBe(0)
  })

  it('R4 can select each of the six starters with crafted tapes', () => {
    for (let starter = 0; starter < 6; starter += 1) {
      const tape = [...Array.from({ length: 53 }, () => 0), starter]
      const result = initializeGame(
        { gameId: 'g', seats: SEATS },
        { nowMs: 0, randomWords: tape },
      )
      expect(result.ok).toBe(true)
      if (!result.ok || result.state.phase.kind !== 'question') return
      expect(result.state.phase.activePlayerId).toBe(SEATS[starter].playerId)
    }
  })
})
