import { getAuthUserId } from '@convex-dev/auth/server'
import type { Doc, Id } from '../_generated/dataModel'
import type { MutationCtx, QueryCtx } from '../_generated/server'
import { appError } from './errors'

export async function requireUserId(
  ctx: QueryCtx | MutationCtx,
): Promise<Id<'users'>> {
  const userId = await getAuthUserId(ctx)
  if (userId === null) {
    throw appError('UNAUTHENTICATED', 'Sign in is required.')
  }
  return userId
}

export async function requireUser(
  ctx: QueryCtx | MutationCtx,
): Promise<Doc<'users'>> {
  const userId = await requireUserId(ctx)
  const user = await ctx.db.get('users', userId)
  if (user === null || user.status !== 'active') {
    throw appError('UNAUTHENTICATED', 'Sign in is required.')
  }
  return user
}
