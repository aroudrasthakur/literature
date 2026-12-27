import { paginationOptsValidator } from 'convex/server'
import { v } from 'convex/values'
import { query } from './_generated/server'
import { requireUser } from './lib/auth'
import { appError } from './lib/errors'

export const get = query({
  args: { gameId: v.id('games') },
  handler: async (ctx, args) => {
    const user = await requireUser(ctx)
    const seat = await ctx.db
      .query('gameSeats')
      .withIndex('by_game_user', (q) =>
        q.eq('gameId', args.gameId).eq('originalUserId', user._id),
      )
      .unique()
    if (seat === null) {
      throw appError('FORBIDDEN', 'You are not a participant in this match.')
    }

    const result = await ctx.db
      .query('gameResults')
      .withIndex('by_game', (q) => q.eq('gameId', args.gameId))
      .unique()
    if (result === null) {
      return null
    }
    return {
      gameId: result.gameId,
      winnerTeam: result.winnerTeam,
      scoreA: result.scoreA,
      scoreB: result.scoreB,
      finishedAt: result.finishedAt,
      rulesetVersion: result.rulesetVersion,
      participants: result.participants.map((participant) => ({
        seatIndex: participant.seatIndex,
        enginePlayerId: participant.enginePlayerId,
        teamId: participant.teamId,
        originalKind: participant.originalUserId === null ? 'bot' : 'human',
        controllerKind: participant.controllerKind,
        humanActionCount: participant.humanActionCount ?? null,
        botActionCount: participant.botActionCount ?? null,
        humanEvidence: participant.humanEvidence ?? null,
        segments: participant.segments ?? [],
      })),
    }
  },
})

export const listMine = query({
  args: { paginationOpts: paginationOptsValidator },
  handler: async (ctx, args) => {
    const user = await requireUser(ctx)
    return await ctx.db
      .query('userGameHistory')
      .withIndex('by_user_finished', (q) => q.eq('userId', user._id))
      .order('desc')
      .paginate(args.paginationOpts)
  },
})
