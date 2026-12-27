import { getPlayerObservation, type GameState } from '@literature/game-engine'
import { v } from 'convex/values'
import { mutation, query } from './_generated/server'
import { requireUser } from './lib/auth'
import { enforceRateLimit } from './lib/rateLimits'
import { planBotJobs } from './lib/bots'
import { executeSeatAction } from './lib/commands'
import { playerActionValidator } from './lib/engineValidators'
import { appError } from './lib/errors'

export const getView = query({
  args: { gameId: v.id('games') },
  handler: async (ctx, args) => {
    const user = await requireUser(ctx)
    const game = await ctx.db.get('games', args.gameId)
    if (game === null) {
      throw appError('GAME_NOT_FOUND', 'Game not found.')
    }

    const seat = await ctx.db
      .query('gameSeats')
      .withIndex('by_game_user', (q) =>
        q.eq('gameId', game._id).eq('originalUserId', user._id),
      )
      .unique()
    if (seat === null) {
      throw appError('FORBIDDEN', 'You are not a participant in this match.')
    }

    const observation = getPlayerObservation(
      game.engineState as GameState,
      seat.enginePlayerId,
      game.engineState.lastAcceptedAtMs,
    )

    return {
      gameId: game._id,
      runState: game.runState,
      clock: game.clock,
      controllerEpoch: seat.controllerEpoch,
      connectionState: seat.connectionState,
      graceUsed: seat.graceUsed,
      graceExpiresAt: game.graceExpiresAt,
      catchupRequired:
        seat.controllerKind === 'bot' &&
        seat.originalUserId !== null &&
        game.runState !== 'finished' &&
        game.runState !== 'cancelled',
      deliveryTail: seat.deliveryTail ?? 0,
      acknowledgedSequence: seat.acknowledgedSequence ?? 0,
      observation,
    }
  },
})

export const submitAction = mutation({
  args: {
    gameId: v.id('games'),
    actionId: v.string(),
    expectedPhaseId: v.number(),
    expectedRevision: v.number(),
    controllerEpoch: v.number(),
    sessionEpoch: v.number(),
    action: playerActionValidator,
  },
  handler: async (ctx, args) => {
    const user = await requireUser(ctx)
    await enforceRateLimit(ctx, 'submitAction', user._id)
    const game = await ctx.db.get('games', args.gameId)
    if (game === null) {
      throw appError('GAME_NOT_FOUND', 'Game not found.')
    }
    if (game.runState === 'cancelled') {
      throw appError('GAME_CANCELLED', 'This match was cancelled.')
    }
    const seat = await ctx.db
      .query('gameSeats')
      .withIndex('by_game_user', (q) =>
        q.eq('gameId', game._id).eq('originalUserId', user._id),
      )
      .unique()
    if (seat === null) {
      throw appError('FORBIDDEN', 'You are not a participant in this match.')
    }

    const result = await executeSeatAction(ctx, {
      game,
      seat,
      actionId: args.actionId,
      expectedPhaseId: args.expectedPhaseId,
      expectedRevision: args.expectedRevision,
      controllerEpoch: args.controllerEpoch,
      expectedController: 'human',
      sessionEpoch: args.sessionEpoch,
      action: args.action,
    })
    if (result.status === 'accepted') {
      await planBotJobs(ctx, game._id)
    }
    return result
  },
})

export const activeMine = query({
  args: {},
  handler: async (ctx) => {
    const user = await requireUser(ctx)
    const seats = await ctx.db
      .query('gameSeats')
      .withIndex('by_user', (q) => q.eq('originalUserId', user._id))
      .take(8)
    for (const seat of seats) {
      const game = await ctx.db.get('games', seat.gameId)
      if (
        game !== null &&
        (game.runState === 'running' || game.runState === 'paused')
      ) {
        return {
          gameId: game._id,
          roomId: game.roomId,
          runState: game.runState,
        }
      }
    }
    return null
  },
})
