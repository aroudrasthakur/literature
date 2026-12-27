import { HOUR, MINUTE, RateLimiter } from '@convex-dev/rate-limiter'
import { components } from '../_generated/api'
import type { Id } from '../_generated/dataModel'
import type { MutationCtx } from '../_generated/server'
import { appError } from './errors'

// Technical defaults for abuse prevention. Heartbeats stay unlimited here
// because a connected client is expected to ping about every 5 seconds.
export const rateLimiter = new RateLimiter(components.rateLimiter, {
  createRoom: { kind: 'token bucket', rate: 80, period: HOUR, capacity: 80 },
  joinRoom: { kind: 'token bucket', rate: 30, period: MINUTE, capacity: 10 },
  submitAction: {
    kind: 'token bucket',
    rate: 120,
    period: MINUTE,
    capacity: 30,
  },
  connect: { kind: 'token bucket', rate: 30, period: MINUTE, capacity: 8 },
  catchup: { kind: 'token bucket', rate: 180, period: MINUTE, capacity: 40 },
})

export async function enforceRateLimit(
  ctx: MutationCtx,
  name: 'createRoom' | 'joinRoom' | 'submitAction' | 'connect' | 'catchup',
  userId: Id<'users'>,
): Promise<void> {
  const status = await rateLimiter.limit(ctx, name, { key: userId })
  if (!status.ok) {
    throw appError('RATE_LIMITED', 'Too many requests. Try again later.')
  }
}
