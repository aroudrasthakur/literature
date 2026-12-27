import type { SeatIndex, TeamId } from '@literature/game-engine'

export function teamForSeat(seatIndex: SeatIndex): TeamId {
  return seatIndex % 2 === 0 ? 'A' : 'B'
}

export function enginePlayerIdForSeat(seatIndex: SeatIndex): string {
  const team = teamForSeat(seatIndex)
  const number = Math.floor(seatIndex / 2) + 1
  return `${team}${number}`
}

export const SEAT_INDEXES: SeatIndex[] = [0, 1, 2, 3, 4, 5]
