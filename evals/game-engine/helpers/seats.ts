import type { Seat } from '@literature/game-engine'

export const SEATS: readonly Seat[] = [
  { playerId: 'A1', teamId: 'A', seatIndex: 0 },
  { playerId: 'B1', teamId: 'B', seatIndex: 1 },
  { playerId: 'A2', teamId: 'A', seatIndex: 2 },
  { playerId: 'B2', teamId: 'B', seatIndex: 3 },
  { playerId: 'A3', teamId: 'A', seatIndex: 4 },
  { playerId: 'B3', teamId: 'B', seatIndex: 5 },
]

export const PLAYERS = ['A1', 'B1', 'A2', 'B2', 'A3', 'B3'] as const

export const NOW = 5_000
export const QUESTION_EXPIRES = 35_000
