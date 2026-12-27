import { v } from 'convex/values'
import { internalMutation, mutation } from './_generated/server'
import { requireUser } from './lib/auth'
import { enforceRateLimit } from './lib/rateLimits'
import {
  connectSeat,
  expireGameGrace,
  expireSeatLease,
  heartbeatSeat,
} from './lib/presence'

export const connect = mutation({
  args: { gameId: v.id('games') },
  handler: async (ctx, args) => {
    const user = await requireUser(ctx)
    await enforceRateLimit(ctx, 'connect', user._id)
    return await connectSeat(ctx, args.gameId, user._id)
  },
})

export const heartbeat = mutation({
  args: {
    gameId: v.id('games'),
    sessionEpoch: v.number(),
  },
  returns: v.null(),
  handler: async (ctx, args) => {
    const user = await requireUser(ctx)
    await heartbeatSeat(ctx, {
      gameId: args.gameId,
      userId: user._id,
      sessionEpoch: args.sessionEpoch,
    })
    return null
  },
})

export const expireLease = internalMutation({
  args: {
    gameId: v.id('games'),
    seatId: v.id('gameSeats'),
    sessionEpoch: v.number(),
  },
  returns: v.null(),
  handler: async (ctx, args) => {
    await expireSeatLease(ctx, args)
    return null
  },
})

export const expireGrace = internalMutation({
  args: {
    gameId: v.id('games'),
    pauseGeneration: v.number(),
  },
  returns: v.null(),
  handler: async (ctx, args) => {
    await expireGameGrace(ctx, args.gameId, args.pauseGeneration)
    return null
  },
})
