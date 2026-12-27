import { vGoogleProfile } from '@convex-dev/auth/methods/google/server'
import { v } from 'convex/values'
import { internalMutation, mutation, query } from './_generated/server'
import { requireUser } from './lib/auth'

export const createUser = internalMutation({
  args: {
    method: v.union(
      v.object({
        name: v.literal('google'),
        profile: vGoogleProfile,
      }),
      v.object({
        name: v.literal('emailPassword'),
        profile: v.object({}),
      }),
    ),
  },
  returns: v.id('users'),
  handler: async (ctx, args) => {
    const googleName =
      args.method.name === 'google'
        ? args.method.profile.name?.trim()
        : undefined
    const displayName =
      googleName !== undefined && googleName.length > 0
        ? googleName.slice(0, 40)
        : 'Player'
    const avatar =
      args.method.name === 'google' ? args.method.profile.picture : undefined

    return await ctx.db.insert('users', {
      displayName,
      avatar,
      status: 'active',
      createdAt: Date.now(),
      signInMethod: args.method.name,
    })
  },
})

export const me = query({
  args: {},
  handler: async (ctx) => {
    const user = await requireUser(ctx)
    return {
      id: user._id,
      displayName: user.displayName,
      avatar: user.avatar ?? null,
      status: user.status,
      signInMethod: user.signInMethod ?? null,
    }
  },
})

export const updateProfile = mutation({
  args: {
    displayName: v.string(),
    avatar: v.optional(v.string()),
  },
  handler: async (ctx, args) => {
    const user = await requireUser(ctx)
    const displayName = args.displayName.trim()
    if (displayName.length === 0 || displayName.length > 40) {
      throw new Error('Display name must be between 1 and 40 characters.')
    }
    await ctx.db.patch('users', user._id, {
      displayName,
      avatar: args.avatar,
    })
  },
})
