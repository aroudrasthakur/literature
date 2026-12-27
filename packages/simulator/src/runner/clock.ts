/**
 * Logical thinking time. It depends only on the public phase kind (through the
 * range), the public time remaining and the seat's timing stream.
 */
import type { RandomSource } from '../rng/streams.ts'
import type { TimeRange } from './config.ts'

/** Returns a delay in [0, remainingMs - 1], so the action beats the deadline. */
export function thinkingTimeMs(
  range: TimeRange,
  remainingMs: number,
  random: RandomSource,
): number {
  const delay = range.minMs + random.int(range.maxMs - range.minMs + 1)
  if (range.maxMs < remainingMs) return delay
  // Less time is left than the range needs: scale the draw to what remains.
  return Math.floor((delay * remainingMs) / (range.maxMs + 1))
}
