import { v } from 'convex/values'
import { internalMutation } from './_generated/server'
import { commitBotJob, planBotJobs } from './lib/bots'

export const plan = internalMutation({
  args: { gameId: v.id('games') },
  returns: v.null(),
  handler: async (ctx, args) => {
    await planBotJobs(ctx, args.gameId)
    return null
  },
})

export const commitAction = internalMutation({
  args: { jobId: v.id('botJobs') },
  returns: v.null(),
  handler: async (ctx, args) => {
    await commitBotJob(ctx, args.jobId)
    return null
  },
})
