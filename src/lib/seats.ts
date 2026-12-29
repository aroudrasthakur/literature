import type { TeamId } from '@literature/game-engine/client'

export const SEAT_INDEXES = [0, 1, 2, 3, 4, 5] as const

export function teamForSeat(seatIndex: number): TeamId {
  return seatIndex % 2 === 0 ? 'A' : 'B'
}

export function playerIdForSeat(seatIndex: number): string {
  return `${teamForSeat(seatIndex)}${Math.floor(seatIndex / 2) + 1}`
}

/** Seats counted clockwise from the viewer, who is always 0. */
export function visualSeatOffset(
  seatIndex: number,
  viewerSeatIndex: number,
): number {
  return (seatIndex - viewerSeatIndex + 6) % 6
}

/** Clockwise offsets of each side of the table, in the order they appear left to right. */
export const OWN_SIDE_OFFSETS = [4, 0, 2] as const
export const FAR_SIDE_OFFSETS = [5, 3, 1] as const

/** Names by seat, with the seat number added when two people share a name. */
export function distinctSeatNames(
  members: readonly { seatIndex: number; displayName: string }[],
): Map<number, string> {
  return new Map(
    members.map(({ seatIndex, displayName }) => {
      const isShared = members.some(
        (other) =>
          other.seatIndex !== seatIndex && other.displayName === displayName,
      )
      return [
        seatIndex,
        isShared ? `${displayName} ${seatIndex + 1}` : displayName,
      ]
    }),
  )
}
