import { ConvexError } from 'convex/values'

export function errorMessage(error: unknown): string {
  if (error instanceof ConvexError) {
    const data = error.data as { message?: string }
    if (typeof data.message === 'string' && data.message.length > 0) {
      return data.message
    }
  }
  if (error instanceof Error && error.message.length > 0) {
    return error.message
  }
  return 'Something went wrong. Please try again.'
}

/** Explains a play the server turned down, without exposing its error code. */
export function rejectedPlayMessage(code: string | undefined): string {
  switch (code) {
    case 'STALE_PHASE':
    case 'STALE_REVISION':
      return 'The table moved on before that play arrived. Check the table and try again.'
    case 'DEADLINE_EXPIRED':
      return 'Time ran out before that play arrived.'
    case 'ALREADY_VOTED':
      return 'You have already voted this round.'
    case 'ALREADY_VOLUNTEERED':
      return 'You have already volunteered.'
    default:
      return 'That play wasn’t accepted. Check the table and try again.'
  }
}
