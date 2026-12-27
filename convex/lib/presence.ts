import { internal } from '../_generated/api'
import type { Doc, Id } from '../_generated/dataModel'
import type { MutationCtx } from '../_generated/server'
import { planBotJobs } from './bots'
import { pauseClock, resumeClock } from './clock'
import { processDueDeadline, scheduleGameDeadline } from './commands'
import { appError } from './errors'

export const LEASE_MS = 15_000
export const GRACE_MS = 30_000

async function listGameSeats(
  ctx: MutationCtx,
  gameId: Id<'games'>,
): Promise<Doc<'gameSeats'>[]> {
  return await ctx.db
    .query('gameSeats')
    .withIndex('by_game', (q) => q.eq('gameId', gameId))
    .take(6)
}

function disconnectedHumans(seats: Doc<'gameSeats'>[]): Doc<'gameSeats'>[] {
  return seats.filter(
    (seat) =>
      seat.originalUserId !== null && seat.connectionState === 'disconnected',
  )
}

async function getSeatLease(
  ctx: MutationCtx,
  gameId: Id<'games'>,
  seatId: Id<'gameSeats'>,
): Promise<Doc<'presenceLeases'> | null> {
  return await ctx.db
    .query('presenceLeases')
    .withIndex('by_game_seat', (q) =>
      q.eq('gameId', gameId).eq('seatId', seatId),
    )
    .unique()
}

async function scheduleLeaseExpiry(
  ctx: MutationCtx,
  lease: {
    gameId: Id<'games'>
    seatId: Id<'gameSeats'>
    sessionEpoch: number
    expiresAt: number
  },
): Promise<void> {
  const delayMs = Math.max(0, lease.expiresAt - Date.now())
  await ctx.scheduler.runAfter(delayMs, internal.presence.expireLease, {
    gameId: lease.gameId,
    seatId: lease.seatId,
    sessionEpoch: lease.sessionEpoch,
  })
}

async function upsertLease(
  ctx: MutationCtx,
  args: {
    gameId: Id<'games'>
    seatId: Id<'gameSeats'>
    sessionEpoch: number
    now: number
  },
): Promise<void> {
  const expiresAt = args.now + LEASE_MS
  const existing = await getSeatLease(ctx, args.gameId, args.seatId)
  if (existing === null) {
    await ctx.db.insert('presenceLeases', {
      gameId: args.gameId,
      seatId: args.seatId,
      sessionEpoch: args.sessionEpoch,
      lastSeenAt: args.now,
      expiresAt,
      state: 'active',
    })
  } else {
    await ctx.db.patch('presenceLeases', existing._id, {
      sessionEpoch: args.sessionEpoch,
      lastSeenAt: args.now,
      expiresAt,
      state: 'active',
    })
  }
  await scheduleLeaseExpiry(ctx, {
    gameId: args.gameId,
    seatId: args.seatId,
    sessionEpoch: args.sessionEpoch,
    expiresAt,
  })
}

async function cancelGame(
  ctx: MutationCtx,
  game: Doc<'games'>,
  now: number,
): Promise<void> {
  await ctx.db.patch('games', game._id, {
    runState: 'cancelled',
    clock: { ...game.clock, running: false },
    timerGeneration: game.timerGeneration + 1,
    timerJobId: null,
    pauseGeneration: game.pauseGeneration + 1,
    graceExpiresAt: null,
    graceJobId: null,
    finishedAt: now,
  })
  await ctx.db.patch('rooms', game.roomId, {
    status: 'closed',
    updatedAt: now,
  })
}

async function pauseForGrace(
  ctx: MutationCtx,
  game: Doc<'games'>,
  now: number,
): Promise<void> {
  const pauseGeneration = game.pauseGeneration + 1
  const graceExpiresAt = now + GRACE_MS
  const graceJobId = await ctx.scheduler.runAfter(
    GRACE_MS,
    internal.presence.expireGrace,
    {
      gameId: game._id,
      pauseGeneration,
    },
  )
  await ctx.db.patch('games', game._id, {
    runState: 'paused',
    clock: pauseClock(game.clock, now),
    timerGeneration: game.timerGeneration + 1,
    timerJobId: null,
    pauseGeneration,
    graceExpiresAt,
    graceJobId,
  })
}

async function resumeGame(
  ctx: MutationCtx,
  game: Doc<'games'>,
  now: number,
): Promise<void> {
  await ctx.db.patch('games', game._id, {
    runState: 'running',
    clock: resumeClock(game.clock, now),
    graceExpiresAt: null,
    graceJobId: null,
  })
  const updated = await ctx.db.get('games', game._id)
  if (updated === null) {
    return
  }
  await scheduleGameDeadline(ctx, updated)
  await planBotJobs(ctx, game._id)
}

async function substituteDisconnectedHumans(
  ctx: MutationCtx,
  gameId: Id<'games'>,
): Promise<void> {
  const seats = await listGameSeats(ctx, gameId)
  for (const seat of seats) {
    if (
      seat.originalUserId === null ||
      seat.connectionState !== 'disconnected' ||
      seat.controllerKind === 'bot'
    ) {
      continue
    }
    await ctx.db.patch('gameSeats', seat._id, {
      controllerKind: 'bot',
      controllerEpoch: seat.controllerEpoch + 1,
    })
  }
}

export async function startHumanLeases(
  ctx: MutationCtx,
  gameId: Id<'games'>,
): Promise<void> {
  const now = Date.now()
  const seats = await listGameSeats(ctx, gameId)
  for (const seat of seats) {
    if (seat.originalUserId === null) {
      continue
    }
    const sessionEpoch = seat.activeConnectionEpoch + 1
    await ctx.db.patch('gameSeats', seat._id, {
      connectionState: 'connected',
      activeConnectionEpoch: sessionEpoch,
    })
    await upsertLease(ctx, {
      gameId,
      seatId: seat._id,
      sessionEpoch,
      now,
    })
  }
}

export async function connectSeat(
  ctx: MutationCtx,
  gameId: Id<'games'>,
  userId: Id<'users'>,
): Promise<{ sessionEpoch: number; controllerEpoch: number }> {
  const game = await ctx.db.get('games', gameId)
  if (game === null) {
    throw appError('GAME_NOT_FOUND', 'Game not found.')
  }
  if (game.runState === 'cancelled') {
    throw appError('GAME_CANCELLED', 'This match was cancelled.')
  }
  const seat = await ctx.db
    .query('gameSeats')
    .withIndex('by_game_user', (q) =>
      q.eq('gameId', gameId).eq('originalUserId', userId),
    )
    .unique()
  if (seat === null) {
    throw appError('FORBIDDEN', 'You are not a participant in this match.')
  }

  const now = Date.now()
  const sessionEpoch = seat.activeConnectionEpoch + 1
  await ctx.db.patch('gameSeats', seat._id, {
    connectionState: 'connected',
    activeConnectionEpoch: sessionEpoch,
    catchupSessionEpoch: seat.controllerKind === 'bot' ? sessionEpoch : null,
  })
  await upsertLease(ctx, {
    gameId,
    seatId: seat._id,
    sessionEpoch,
    now,
  })

  const latest = await ctx.db.get('games', gameId)
  if (latest !== null && latest.runState === 'paused') {
    const seats = await listGameSeats(ctx, gameId)
    if (disconnectedHumans(seats).length === 0) {
      await resumeGame(ctx, latest, now)
    }
  }

  const updatedSeat = await ctx.db.get('gameSeats', seat._id)
  return {
    sessionEpoch,
    controllerEpoch: updatedSeat?.controllerEpoch ?? seat.controllerEpoch,
  }
}

export async function heartbeatSeat(
  ctx: MutationCtx,
  args: {
    gameId: Id<'games'>
    userId: Id<'users'>
    sessionEpoch: number
  },
): Promise<void> {
  const game = await ctx.db.get('games', args.gameId)
  if (game === null) {
    throw appError('GAME_NOT_FOUND', 'Game not found.')
  }
  if (game.runState === 'cancelled' || game.runState === 'finished') {
    return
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

  const now = Date.now()
  const lease = await getSeatLease(ctx, args.gameId, seat._id)
  if (lease === null || lease.sessionEpoch !== args.sessionEpoch) {
    throw appError('STALE_CONNECTION', 'This connection is no longer active.')
  }
  await ctx.db.patch('presenceLeases', lease._id, {
    lastSeenAt: now,
    expiresAt: now + LEASE_MS,
    state: 'active',
  })
}

export async function expireSeatLease(
  ctx: MutationCtx,
  args: {
    gameId: Id<'games'>
    seatId: Id<'gameSeats'>
    sessionEpoch: number
  },
): Promise<void> {
  const lease = await getSeatLease(ctx, args.gameId, args.seatId)
  if (
    lease === null ||
    lease.sessionEpoch !== args.sessionEpoch ||
    lease.state !== 'active'
  ) {
    return
  }

  const now = Date.now()
  if (now < lease.expiresAt) {
    await scheduleLeaseExpiry(ctx, {
      gameId: lease.gameId,
      seatId: lease.seatId,
      sessionEpoch: lease.sessionEpoch,
      expiresAt: lease.expiresAt,
    })
    return
  }

  await ctx.db.patch('presenceLeases', lease._id, { state: 'expired' })
  await handleDisconnect(ctx, args.gameId, args.seatId, args.sessionEpoch)
}

async function handleDisconnect(
  ctx: MutationCtx,
  gameId: Id<'games'>,
  seatId: Id<'gameSeats'>,
  sessionEpoch: number,
): Promise<void> {
  let game = await ctx.db.get('games', gameId)
  const seat = await ctx.db.get('gameSeats', seatId)
  if (
    game === null ||
    seat === null ||
    seat.originalUserId === null ||
    seat.activeConnectionEpoch !== sessionEpoch ||
    seat.connectionState === 'disconnected'
  ) {
    return
  }
  if (game.runState === 'finished' || game.runState === 'cancelled') {
    return
  }

  game = await processDueDeadline(ctx, game)
  if (game.runState === 'finished' || game.runState === 'cancelled') {
    return
  }

  const disconnectPatch: {
    connectionState: 'disconnected'
    acknowledgedSequence?: number
  } = { connectionState: 'disconnected' }
  if (seat.controllerKind === 'human') {
    const latestEvent = await ctx.db
      .query('seatEvents')
      .withIndex('by_game_seat_sequence', (q) =>
        q.eq('gameId', gameId).eq('seatId', seat._id),
      )
      .order('desc')
      .first()
    disconnectPatch.acknowledgedSequence =
      latestEvent?.deliverySequence ?? seat.acknowledgedSequence ?? 0
  }
  await ctx.db.patch('gameSeats', seat._id, disconnectPatch)

  const now = Date.now()
  const seats = await listGameSeats(ctx, gameId)
  if (disconnectedHumans(seats).length >= 2) {
    await cancelGame(ctx, game, now)
    return
  }

  const latestSeat = await ctx.db.get('gameSeats', seatId)
  if (latestSeat === null) {
    return
  }

  if (!latestSeat.graceUsed) {
    await ctx.db.patch('gameSeats', latestSeat._id, { graceUsed: true })
    const latestGame = await ctx.db.get('games', gameId)
    if (latestGame !== null && latestGame.runState === 'running') {
      await pauseForGrace(ctx, latestGame, now)
    }
    return
  }

  if (latestSeat.controllerKind !== 'bot') {
    await ctx.db.patch('gameSeats', latestSeat._id, {
      controllerKind: 'bot',
      controllerEpoch: latestSeat.controllerEpoch + 1,
    })
  }
  await planBotJobs(ctx, gameId)
}

export async function expireGameGrace(
  ctx: MutationCtx,
  gameId: Id<'games'>,
  pauseGeneration: number,
): Promise<void> {
  const game = await ctx.db.get('games', gameId)
  if (
    game === null ||
    game.runState !== 'paused' ||
    game.pauseGeneration !== pauseGeneration
  ) {
    return
  }

  const now = Date.now()
  if (game.graceExpiresAt !== null && now < game.graceExpiresAt) {
    await ctx.scheduler.runAfter(
      game.graceExpiresAt - now,
      internal.presence.expireGrace,
      { gameId, pauseGeneration },
    )
    return
  }

  await substituteDisconnectedHumans(ctx, gameId)
  const latest = await ctx.db.get('games', gameId)
  if (latest === null || latest.runState !== 'paused') {
    return
  }
  await resumeGame(ctx, latest, now)
}
