import { v } from 'convex/values'
import { internalMutation } from './_generated/server'
import { planBotJobs } from './lib/bots'
import { executeTimerExpiry } from './lib/commands'

export const expirePhase = internalMutation({
  args: {
    gameId: v.id('games'),
    expectedPhaseId: v.number(),
    timerGeneration: v.number(),
  },
  handler: async (ctx, args) => {
    const game = await ctx.db.get('games', args.gameId)
    if (game === null) {
      return
    }
    if (game.timerGeneration !== args.timerGeneration) {
      return
    }
    await executeTimerExpiry(ctx, game, args.expectedPhaseId)
    await planBotJobs(ctx, game._id)
  },
})
