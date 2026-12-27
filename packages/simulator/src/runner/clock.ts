/**
 * Logical thinking time. It is drawn before a seat's observation exists, from
 * the public phase kind, the public time remaining and the seat's own stream.
 * Nothing private can influence it, because nothing private is passed in.
 */
import type { PublicGameView } from '@literature/game-engine/client'
import { candidateSeats } from '../record/actors.ts'
import type { RandomSource, RandomStream } from '../rng/streams.ts'
import type { ActivePhaseKind, GenerationConfig, TimeRange } from './config.ts'

/**
 * Quantiles of a log-normal curve in 1/65536ths: from the minimum to the
 * median, and from the median to the maximum. Stored as integers because
 * `Math.exp` may differ between JavaScript versions.
 */
const BELOW = [
  0, 17791, 22392, 26049, 29293, 32317, 35219, 38058, 40872, 43694, 46547,
  49453, 52434, 55510, 58702, 62036, 65536,
]
const ABOVE = [
  0, 1036, 2138, 3318, 4590, 5974, 7494, 9183, 11085, 13263, 15812, 18882,
  22728, 27845, 35393, 49298, 65536,
]
const PARTS = 16
const PART_SIZE = 4096
const SCALE = 65536

/** Returns a delay in [0, remainingMs - 1], so the action beats the deadline. */
export function thinkingTimeMs(
  { minMs, medianMs, maxMs }: TimeRange,
  remainingMs: number,
  random: RandomSource,
): number {
  const draw = random.int(2 * PARTS * PART_SIZE)
  const late = draw >= PARTS * PART_SIZE
  const table = late ? ABOVE : BELOW
  const position = draw % (PARTS * PART_SIZE)
  const part = Math.floor(position / PART_SIZE)
  const share =
    table[part] +
    Math.floor(
      ((table[part + 1] - table[part]) * (position % PART_SIZE)) / PART_SIZE,
    )
  const [from, to] = late ? [medianMs, maxMs] : [minMs, medianMs]
  const delay = from + Math.floor(((to - from) * share) / SCALE)
  if (maxMs < remainingMs) return delay
  // Less time is left than the range needs: scale the draw to what remains.
  return Math.floor((delay * remainingMs) / (maxMs + 1))
}

export interface ScheduledSeat {
  readonly playerId: string
  readonly seatIndex: number
  /** When the seat is ready, or null when it would miss the deadline. */
  readonly atMs: number | null
}

/**
 * When each seat of the acting group is ready, soonest first and overruns
 * last. Takes the public view only.
 */
export function scheduleSeats(request: {
  readonly view: PublicGameView
  readonly nowMs: number
  readonly deadlineMs: number
  readonly config: Pick<GenerationConfig, 'thinkingTimeMs' | 'overrunPerMille'>
  readonly timing: readonly RandomStream[]
  readonly order: RandomStream
}): ScheduledSeat[] {
  const { view, nowMs, deadlineMs, config, timing, order } = request
  const { revision } = view
  const kind = view.phase.kind as ActivePhaseKind
  const ties = order.words(timing.length, revision)
  return candidateSeats(view)
    .map((playerId) => {
      const seat = view.players.find((entry) => entry.playerId === playerId)
      if (!seat) throw new Error('Unknown seat')
      const stream = timing[seat.seatIndex]
      const overrun = stream.source(revision, 1).int(1000)
      return {
        playerId,
        seatIndex: seat.seatIndex as number,
        atMs:
          overrun < config.overrunPerMille
            ? null
            : nowMs +
              thinkingTimeMs(
                config.thinkingTimeMs[kind],
                deadlineMs - nowMs,
                stream.source(revision),
              ),
      }
    })
    .sort(
      (a, b) =>
        (a.atMs ?? deadlineMs) - (b.atMs ?? deadlineMs) ||
        ties[a.seatIndex] - ties[b.seatIndex] ||
        a.seatIndex - b.seatIndex,
    )
}
