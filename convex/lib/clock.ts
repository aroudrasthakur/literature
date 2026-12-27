export type GameClock = {
  wallAnchorMs: number
  logicalAnchorMs: number
  running: boolean
}

export function createClock(nowMs: number): GameClock {
  return {
    wallAnchorMs: nowMs,
    logicalAnchorMs: nowMs,
    running: true,
  }
}

export function logicalNow(clock: GameClock, wallNowMs: number): number {
  if (!clock.running) {
    return clock.logicalAnchorMs
  }
  return clock.logicalAnchorMs + Math.max(0, wallNowMs - clock.wallAnchorMs)
}

export function pauseClock(clock: GameClock, wallNowMs: number): GameClock {
  return {
    wallAnchorMs: wallNowMs,
    logicalAnchorMs: logicalNow(clock, wallNowMs),
    running: false,
  }
}

export function resumeClock(clock: GameClock, wallNowMs: number): GameClock {
  return {
    wallAnchorMs: wallNowMs,
    logicalAnchorMs: clock.logicalAnchorMs,
    running: true,
  }
}

export function wallDeadlineMs(
  clock: GameClock,
  logicalDeadlineMs: number,
): number {
  const remaining = Math.max(0, logicalDeadlineMs - clock.logicalAnchorMs)
  return clock.wallAnchorMs + remaining
}
