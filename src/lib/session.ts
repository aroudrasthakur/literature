const ROOM_KEY = 'literature.roomId'

export function readStoredRoomId(): string | null {
  return sessionStorage.getItem(ROOM_KEY)
}

export function storeRoomId(roomId: string): void {
  sessionStorage.setItem(ROOM_KEY, roomId)
}

export function clearStoredRoomId(): void {
  sessionStorage.removeItem(ROOM_KEY)
}
