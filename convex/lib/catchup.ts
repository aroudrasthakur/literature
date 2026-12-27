import { getPlayerObservation, type GameState } from '@literature/game-engine'
import type { Doc, Id } from '../_generated/dataModel'
import type { MutationCtx, QueryCtx } from '../_generated/server'
import { appError } from './errors'

type DbCtx = QueryCtx | MutationCtx

export function acknowledgedSequence(seat: Doc<'gameSeats'>): number {
  return seat.acknowledgedSequence ?? 0
}

async function requireCatchupSeat(
  ctx: DbCtx,
  args: {
    gameId: Id<'games'>
    userId: Id<'users'>
    sessionEpoch: number
  },
): Promise<{ game: Doc<'games'>; seat: Doc<'gameSeats'> }> {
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
      q.eq('gameId', args.gameId).eq('originalUserId', args.userId),
    )
    .unique()
  if (seat === null) {
    throw appError('FORBIDDEN', 'You are not a participant in this match.')
  }
  if (
    seat.connectionState !== 'connected' ||
    seat.activeConnectionEpoch !== args.sessionEpoch ||
    seat.catchupSessionEpoch !== args.sessionEpoch
  ) {
    throw appError(
      'STALE_CONNECTION',
      'This catch-up session is no longer active.',
    )
  }
  return { game, seat }
}

async function nextSeatEvent(
  ctx: DbCtx,
  seat: Doc<'gameSeats'>,
): Promise<Doc<'seatEvents'> | null> {
  const nextSequence = acknowledgedSequence(seat) + 1
  return await ctx.db
    .query('seatEvents')
    .withIndex('by_game_seat_sequence', (q) =>
      q
        .eq('gameId', seat.gameId)
        .eq('seatId', seat._id)
        .eq('deliverySequence', nextSequence),
    )
    .unique()
}

export async function getNextCatchupEvent(
  ctx: QueryCtx,
  args: {
    gameId: Id<'games'>
    userId: Id<'users'>
    sessionEpoch: number
  },
) {
  const { game, seat } = await requireCatchupSeat(ctx, args)
  const next = await nextSeatEvent(ctx, seat)
  if (next !== null) {
    return {
      status: 'event' as const,
      sequence: next.deliverySequence,
      payload: next.authorizedPayload,
    }
  }
  if (game.runState === 'finished') {
    return { status: 'finished' as const }
  }
  return { status: 'caught_up' as const }
}

export async function acknowledgeCatchupEvent(
  ctx: MutationCtx,
  args: {
    gameId: Id<'games'>
    userId: Id<'users'>
    sessionEpoch: number
    sequence: number
  },
): Promise<void> {
  const { seat } = await requireCatchupSeat(ctx, args)
  const current = acknowledgedSequence(seat)
  if (args.sequence === current) {
    return
  }
  if (args.sequence !== current + 1) {
    throw appError(
      'CATCHUP_SEQUENCE',
      'Catch-up events must be acknowledged in order.',
    )
  }
  const next = await nextSeatEvent(ctx, seat)
  if (next === null || next.deliverySequence !== args.sequence) {
    throw appError(
      'CATCHUP_SEQUENCE',
      'That catch-up event is not the current one.',
    )
  }
  await ctx.db.patch('gameSeats', seat._id, {
    acknowledgedSequence: args.sequence,
  })
}

export async function acknowledgeLiveDelivery(
  ctx: MutationCtx,
  args: {
    gameId: Id<'games'>
    userId: Id<'users'>
    sessionEpoch: number
    sequence: number
  },
): Promise<void> {
  const game = await ctx.db.get('games', args.gameId)
  if (game === null) {
    throw appError('GAME_NOT_FOUND', 'Game not found.')
  }
  const seat = await ctx.db
    .query('gameSeats')
    .withIndex('by_game_user', (q) =>
      q.eq('gameId', args.gameId).eq('originalUserId', args.userId),
    )
    .unique()
  if (seat === null) {
    throw appError('FORBIDDEN', 'You are not a participant in this match.')
  }
  if (
    seat.connectionState !== 'connected' ||
    seat.activeConnectionEpoch !== args.sessionEpoch
  ) {
    throw appError('STALE_CONNECTION', 'This connection is no longer active.')
  }
  if (seat.catchupSessionEpoch != null) {
    throw appError(
      'CATCHUP_SEQUENCE',
      'Finish catch-up before acknowledging live events.',
    )
  }
  const current = acknowledgedSequence(seat)
  if (args.sequence === current) {
    return
  }
  if (args.sequence < current) {
    throw appError('CATCHUP_SEQUENCE', 'Acknowledgments cannot move backward.')
  }
  const tail = seat.deliveryTail ?? 0
  if (args.sequence > tail) {
    throw appError(
      'CATCHUP_SEQUENCE',
      'That event has not been authorized for this seat.',
    )
  }
  await ctx.db.patch('gameSeats', seat._id, {
    acknowledgedSequence: args.sequence,
  })
}

export async function completeCatchup(
  ctx: MutationCtx,
  args: {
    gameId: Id<'games'>
    userId: Id<'users'>
    sessionEpoch: number
  },
) {
  const { game, seat } = await requireCatchupSeat(ctx, args)
  const next = await nextSeatEvent(ctx, seat)
  if (next !== null) {
    return { status: 'behind' as const }
  }

  if (game.runState === 'finished') {
    await ctx.db.patch('gameSeats', seat._id, { catchupSessionEpoch: null })
    return { status: 'finished' as const }
  }

  if (seat.controllerKind !== 'bot') {
    throw appError('NOT_CONTROLLER', 'This seat is not waiting for reclaim.')
  }

  const controllerEpoch = seat.controllerEpoch + 1
  await ctx.db.patch('gameSeats', seat._id, {
    controllerKind: 'human',
    controllerEpoch,
    catchupSessionEpoch: null,
  })

  const observation = getPlayerObservation(
    game.engineState as GameState,
    seat.enginePlayerId,
    game.engineState.lastAcceptedAtMs,
  )
  return {
    status: 'reclaimed' as const,
    controllerEpoch,
    observation,
  }
}
