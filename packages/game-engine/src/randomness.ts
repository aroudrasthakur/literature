const UINT32_RANGE = 0x1_0000_0000

export function isRandomWord(value: unknown): value is number {
  return (
    typeof value === 'number' &&
    Number.isInteger(value) &&
    value >= 0 &&
    value <= 0xffff_ffff
  )
}

export function validateRandomTape(
  words: readonly unknown[],
): words is readonly number[] {
  return words.every((word) => isRandomWord(word))
}

export class RandomTape {
  private index = 0
  private readonly words: readonly number[]

  constructor(words: readonly number[]) {
    this.words = words
  }

  consumed(): number {
    return this.index
  }

  draw(bound: number): number | null {
    if (!Number.isInteger(bound) || bound < 1) {
      throw new Error('Invalid random bound')
    }
    if (bound === 1) {
      return 0
    }
    const limit = Math.floor(UINT32_RANGE / bound) * bound
    while (this.index < this.words.length) {
      const word = this.words[this.index]
      this.index += 1
      if (word < limit) {
        return word % bound
      }
    }
    return null
  }
}

export function shuffleDeck(
  cards: readonly string[],
  tape: RandomTape,
): string[] | null {
  const deck = cards.slice()
  for (let index = deck.length - 1; index >= 1; index -= 1) {
    const swapWith = tape.draw(index + 1)
    if (swapWith === null) {
      return null
    }
    const current = deck[index]
    deck[index] = deck[swapWith]
    deck[swapWith] = current
  }
  return deck
}
