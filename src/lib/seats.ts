export function playerIdForSeat(seatIndex: number): string {
  const team = seatIndex % 2 === 0 ? 'A' : 'B'
  const number = Math.floor(seatIndex / 2) + 1
  return `${team}${number}`
}

export function visualSeatOffset(
  seatIndex: number,
  viewerSeatIndex: number,
): number {
  return (seatIndex - viewerSeatIndex + 6) % 6
}
