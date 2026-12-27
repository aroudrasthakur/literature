export type GameClock = {
  wallAnchorMs: number
  logicalAnchorMs: number
  running: boolean
}

export function logicalNow(clock: GameClock, wallNowMs: number): number {
  if (!clock.running) {
    return clock.logicalAnchorMs
  }
  return clock.logicalAnchorMs + Math.max(0, wallNowMs - clock.wallAnchorMs)
}

export function remainingMs(
  clock: GameClock,
  expiresAtMs: number,
  wallNowMs: number,
): number {
  return Math.max(0, expiresAtMs - logicalNow(clock, wallNowMs))
}

export function formatSeconds(ms: number): string {
  return `${Math.ceil(ms / 1000)}s`
}
