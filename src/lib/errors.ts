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
