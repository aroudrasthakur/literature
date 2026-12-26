import { describe, expect, it } from 'vitest'
import { RandomTape, shuffleDeck } from '../../src/randomness.ts'

describe('R4 randomness', () => {
  it('redraws words at or above the rejection limit for bound 6', () => {
    const tape = new RandomTape([4_294_967_292, 4_294_967_291])
    expect(tape.draw(6)).toBe(4_294_967_291 % 6)
    expect(tape.consumed()).toBe(2)
  })

  it('treats a tape that ends on a rejected word as exhausted', () => {
    const tape = new RandomTape([4_294_967_295])
    expect(tape.draw(6)).toBeNull()
  })

  it('consumes no word when only one candidate remains', () => {
    const tape = new RandomTape([])
    expect(tape.draw(1)).toBe(0)
    expect(tape.consumed()).toBe(0)
  })

  it('shuffles a copy of the input and reports exhaustion', () => {
    const cards = ['a', 'b', 'c']
    const shuffled = shuffleDeck(cards, new RandomTape([1, 0]))
    expect(cards).toEqual(['a', 'b', 'c'])
    expect(shuffled).toEqual(['c', 'a', 'b'])
    expect(shuffleDeck(cards, new RandomTape([]))).toBeNull()
  })
})
