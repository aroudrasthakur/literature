import { ConvexError } from 'convex/values'

export type AppErrorCode =
  | 'UNAUTHENTICATED'
  | 'FORBIDDEN'
  | 'ROOM_NOT_FOUND'
  | 'ROOM_FULL'
  | 'ROOM_NOT_READY'
  | 'ROOM_CLOSED'
  | 'ALREADY_IN_ROOM'
  | 'GAME_PAUSED'
  | 'GAME_NOT_FOUND'
  | 'GAME_CANCELLED'
  | 'STALE_CONNECTION'
  | 'NOT_CONTROLLER'
  | 'STALE_PHASE'
  | 'STALE_REVISION'
  | 'STALE_CONTROLLER'
  | 'ACTION_ID_CONFLICT'
  | 'CATCHUP_NOT_COMPLETE'
  | 'CATCHUP_SEQUENCE'
  | 'INVALID_SEAT'
  | 'INVALID_DIFFICULTY'
  | 'RATE_LIMITED'

export function appError(
  code: AppErrorCode,
  message: string,
): ConvexError<{
  code: AppErrorCode
  message: string
}> {
  return new ConvexError({ code, message })
}
