import type { Millis } from './types.ts'

const MAX_DEADLINE_SPAN_MS = 60_000

export function isGameTime(value: unknown): value is Millis {
  return (
    typeof value === 'number' &&
    Number.isInteger(value) &&
    value >= 0 &&
    Number.isSafeInteger(value) &&
    value <= Number.MAX_SAFE_INTEGER - MAX_DEADLINE_SPAN_MS
  )
}

export function deadlineFrom(nowMs: Millis, durationMs: Millis) {
  return {
    startsAtMs: nowMs,
    expiresAtMs: nowMs + durationMs,
  }
}
