/** Stream vectors, shuffle uniformity and stream independence. */
import { readFileSync } from 'node:fs'
import { canonicalCardIds, initializeGame } from '@literature/game-engine'
import { createStream, SEATS, STREAM_VERSION } from '@literature/simulator'
import type { StreamAddress } from '@literature/simulator'

/** Public test value. It must never generate a dataset. */
export const TEST_SEED = '00'.repeat(32)

interface Vector {
  readonly address: StreamAddress
  readonly position: number
  readonly subPosition: number
  readonly words: readonly number[]
  readonly bounds: readonly number[]
  readonly draws: readonly number[]
}

/** The vectors were produced by the independent Python implementation. */
export function vectorFailures(): string[] {
  const fixture = JSON.parse(
    readFileSync(
      new URL('../fixtures/stream-vectors.json', import.meta.url),
      'utf8',
    ),
  ) as { streamVersion: string; vectors: readonly Vector[] }
  const failures: string[] = []
  if (fixture.streamVersion !== STREAM_VERSION) {
    failures.push(`fixture is for ${fixture.streamVersion}`)
  }
  if (fixture.vectors.length === 0) failures.push('no vectors')
  fixture.vectors.forEach((vector, index) => {
    const stream = createStream(vector.address)
    const words = stream.words(
      vector.words.length,
      vector.position,
      vector.subPosition,
    )
    if (words.join() !== vector.words.join()) {
      failures.push(`vector ${index}: words differ`)
    }
    const source = stream.source(vector.position, vector.subPosition)
    const draws = vector.bounds.map((bound) => source.int(bound))
    if (draws.join() !== vector.draws.join()) {
      failures.push(`vector ${index}: bounded draws differ`)
    }
  })
  return failures
}

export type DealTape = (dealIndex: number) => readonly number[]

export const dealStreamTape: DealTape = (index) =>
  createStream({
    masterSeed: TEST_SEED,
    corpus: 'uniformity',
    scope: 'deal',
    index,
    stream: 'deal',
  }).words(96)

export interface ShuffleStatistics {
  readonly deals: number
  readonly cardSeatMean: number
  readonly cardSeatMax: number
  readonly cardsOverLimit: number
  readonly starter: number
  readonly starterByOwner: number
  readonly neighbourZ: number
  readonly lowBitTuples: number
}

/** Limits from DATASET_EVALS.md section 5.1, for 20,000 deals. */
export const SHUFFLE_DEALS = 20_000
const LIMITS = {
  card: 24.36,
  starter: 20.52,
  starterByOwner: 66.62,
  neighbourZ: 4,
  lowBitTuples: 14_500,
}

export function shuffleStatistics(
  tape: DealTape,
  deals = SHUFFLE_DEALS,
): ShuffleStatistics {
  const cards = canonicalCardIds()
  const cardIndex = new Map(cards.map((card, index) => [card, index]))
  const grid = (rows: number) =>
    Array.from({ length: rows }, () => Array<number>(6).fill(0))
  const cardSeat = grid(54)
  const starters = Array<number>(6).fill(0)
  const starterByOwner = grid(6)
  const tuples = new Set<string>()
  let previous: number[] | null = null
  let same = 0

  for (let deal = 1; deal <= deals; deal += 1) {
    const randomWords = tape(deal)
    const started = initializeGame(
      { gameId: 'uniformity', seats: SEATS },
      { nowMs: 0, randomWords },
    )
    if (!started.ok) throw new Error(started.error.code)
    const owner = Array<number>(54)
    started.state.hands.forEach((hand, seat) =>
      hand.cards.forEach((card) => {
        owner[cardIndex.get(card) as number] = seat
      }),
    )
    const phase = started.state.phase
    if (phase.kind !== 'question') throw new Error('Unexpected first phase')
    const starter = SEATS.findIndex(
      (seat) => seat.playerId === phase.activePlayerId,
    )
    owner.forEach((seat, card) => (cardSeat[card][seat] += 1))
    starters[starter] += 1
    starterByOwner[starter][owner[0]] += 1
    // The shuffle draws whose bounds are 32, 16, 8, 4 and 2.
    tuples.add(
      [32, 16, 8, 4, 2].map((bound) => randomWords[54 - bound] % bound).join(),
    )
    if (previous) {
      same += owner.filter((seat, card) => seat === previous?.[card]).length
    }
    previous = owner
  }

  const chi = (observed: readonly number[], expected: number) =>
    observed.reduce((sum, count) => sum + (count - expected) ** 2 / expected, 0)
  const perCard = cardSeat.map((row) => chi(row, deals / 6))
  const pairs = 54 * (deals - 1)
  return {
    deals,
    cardSeatMean: perCard.reduce((a, b) => a + b, 0) / 54,
    cardSeatMax: Math.max(...perCard),
    cardsOverLimit: perCard.filter((value) => value > LIMITS.card).length,
    starter: chi(starters, deals / 6),
    starterByOwner: chi(starterByOwner.flat(), deals / 36),
    neighbourZ: (same / pairs - 1 / 6) / Math.sqrt(5 / 36 / pairs),
    lowBitTuples: tuples.size,
  }
}

export function shuffleFailures(statistics: ShuffleStatistics): string[] {
  if (statistics.deals !== SHUFFLE_DEALS) {
    return [`limits apply to ${SHUFFLE_DEALS} deals`]
  }
  const failures: string[] = []
  if (statistics.cardsOverLimit > 0) {
    failures.push(`${statistics.cardsOverLimit} cards are not uniform`)
  }
  if (statistics.starter > LIMITS.starter) {
    failures.push('starting player is not uniform')
  }
  if (statistics.starterByOwner > LIMITS.starterByOwner) {
    failures.push('starting player depends on the deal')
  }
  if (Math.abs(statistics.neighbourZ) > LIMITS.neighbourZ) {
    failures.push('neighbouring deals are related')
  }
  if (statistics.lowBitTuples < LIMITS.lowBitTuples) {
    failures.push(
      `only ${statistics.lowBitTuples} distinct low-bit draw tuples`,
    )
  }
  return failures
}

const WORDS_COMPARED = 20_000

/** Pairs of streams that must look unrelated. */
export function independenceFailures(): {
  readonly pairs: number
  readonly largestZ: number
  readonly failures: string[]
} {
  const base: StreamAddress = {
    masterSeed: TEST_SEED,
    corpus: 'independence',
    scope: 'game',
    index: 7,
    stream: 'policy',
    seat: 0,
  }
  const words = (address: StreamAddress, position = 0) =>
    createStream(address).words(2000, position)
  // 2,000 words per position, ten positions each.
  const sample = (address: StreamAddress, offset = 0) =>
    Array.from({ length: WORDS_COMPARED / 2000 }, (_, position) =>
      words(address, position + offset),
    ).flat()

  const reference = sample(base)
  const others: [string, number[]][] = [
    ['seat', sample({ ...base, seat: 1 })],
    ['stream', sample({ ...base, stream: 'timing' })],
    ['index', sample({ ...base, index: 8 })],
    ['corpus', sample({ ...base, corpus: 'independence-2' })],
    ['master seed', sample({ ...base, masterSeed: `${'0'.repeat(63)}1` })],
    ['scope', sample({ ...base, scope: 'deal' })],
    ['position', sample(base, 1)],
  ]
  const failures: string[] = []
  let largestZ = 0
  for (const [name, other] of others) {
    // Correlation of uniform values centred on zero, as a z score.
    let product = 0
    let matchingBits = 0
    for (let i = 0; i < WORDS_COMPARED; i += 1) {
      const x = reference[i] / 2 ** 32 - 0.5
      const y = other[i] / 2 ** 32 - 0.5
      product += x * y * 12
      if ((reference[i] & 7) === (other[i] & 7)) matchingBits += 1
    }
    const correlationZ = Math.abs(product / Math.sqrt(WORDS_COMPARED))
    const lowBitZ = Math.abs(
      (matchingBits - WORDS_COMPARED / 8) /
        Math.sqrt((WORDS_COMPARED * 7) / 64),
    )
    largestZ = Math.max(largestZ, correlationZ, lowBitZ)
    if (correlationZ > 4 || lowBitZ > 4) {
      failures.push(`streams that differ by ${name} are related`)
    }
  }
  return { pairs: others.length, largestZ, failures }
}
