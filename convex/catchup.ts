import { v } from 'convex/values'
import { mutation, query } from './_generated/server'
import { requireUser } from './lib/auth'
import { enforceRateLimit } from './lib/rateLimits'
import {
  acknowledgeCatchupEvent,
  acknowledgeLiveDelivery,
  completeCatchup,
  getNextCatchupEvent,
} from './lib/catchup'

export const getNext = query({
  args: {
    gameId: v.id('games'),
    sessionEpoch: v.number(),
  },
  handler: async (ctx, args) => {
    const user = await requireUser(ctx)
    return await getNextCatchupEvent(ctx, {
      gameId: args.gameId,
      userId: user._id,
      sessionEpoch: args.sessionEpoch,
    })
  },
})

export const acknowledge = mutation({
  args: {
    gameId: v.id('games'),
    sessionEpoch: v.number(),
    sequence: v.number(),
  },
  returns: v.null(),
  handler: async (ctx, args) => {
    const user = await requireUser(ctx)
    await enforceRateLimit(ctx, 'catchup', user._id)
    await acknowledgeCatchupEvent(ctx, {
      gameId: args.gameId,
      userId: user._id,
      sessionEpoch: args.sessionEpoch,
      sequence: args.sequence,
    })
    return null
  },
})

export const acknowledgeLive = mutation({
  args: {
    gameId: v.id('games'),
    sessionEpoch: v.number(),
    sequence: v.number(),
  },
  returns: v.null(),
  handler: async (ctx, args) => {
    const user = await requireUser(ctx)
    await enforceRateLimit(ctx, 'catchup', user._id)
    await acknowledgeLiveDelivery(ctx, {
      gameId: args.gameId,
      userId: user._id,
      sessionEpoch: args.sessionEpoch,
      sequence: args.sequence,
    })
    return null
  },
})

export const complete = mutation({
  args: {
    gameId: v.id('games'),
    sessionEpoch: v.number(),
  },
  handler: async (ctx, args) => {
    const user = await requireUser(ctx)
    await enforceRateLimit(ctx, 'catchup', user._id)
    return await completeCatchup(ctx, {
      gameId: args.gameId,
      userId: user._id,
      sessionEpoch: args.sessionEpoch,
    })
  },
})
