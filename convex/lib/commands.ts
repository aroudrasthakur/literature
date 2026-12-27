import {
  applyAction,
  getCurrentDeadline,
  getPublicState,
  isGameFinished,
  validateInvariants,
  type DomainEvent,
  type GameState,
} from '@literature/game-engine'
import { internal } from '../_generated/api'
import type { Doc, Id } from '../_generated/dataModel'
import type { MutationCtx } from '../_generated/server'
import { buildSeatAttribution } from './attribution'
import { logicalNow, wallDeadlineMs } from './clock'
import { appError } from './errors'
import { projectDomainEventForSeat } from './projection'
import { createRandomTape, digestPayload } from './random'
import { toStoredEngineState, toStoredEvent } from './store'

function handOf(state: GameState, playerId: string): string[] {
  return [
    ...(state.hands.find((hand) => hand.playerId === playerId)?.cards ?? []),
  ]
}

type ControllerKind = 'human' | 'bot' | 'system'

export async function scheduleGameDeadline(
  ctx: MutationCtx,
  game: Doc<'games'>,
): Promise<void> {
  const deadline = getCurrentDeadline(game.engineState as GameState)
  const timerGeneration = game.timerGeneration + 1
  if (game.timerJobId !== null) {
    await ctx.scheduler.cancel(game.timerJobId)
  }

  if (deadline === null || !game.clock.running || game.runState !== 'running') {
    await ctx.db.patch('games', game._id, {
      timerGeneration,
      timerJobId: null,
    })
    return
  }

  const wallNow = Date.now()
  const logicalDeadline = deadline.expiresAtMs
  const delayMs = Math.max(
    0,
    wallDeadlineMs(game.clock, logicalDeadline) - wallNow,
  )
  const timerJobId = await ctx.scheduler.runAfter(
    delayMs,
    internal.timers.expirePhase,
    {
      gameId: game._id,
      expectedPhaseId: deadline.phaseId,
      timerGeneration,
    },
  )
  await ctx.db.patch('games', game._id, {
    timerGeneration,
    timerJobId,
  })
}

async function appendEvents(
  ctx: MutationCtx,
  game: Doc<'games'>,
  previousState: GameState,
  nextState: GameState,
  events: readonly DomainEvent[],
  logicalTimeMs: number,
  wallTimeMs: number,
  controllerKind: ControllerKind,
  controllerEpoch: number | null,
  enginePlayerId: string | null,
): Promise<number> {
  const seats = await ctx.db
    .query('gameSeats')
    .withIndex('by_game', (q) => q.eq('gameId', game._id))
    .take(6)

  let sequence = game.eventSequence
  for (const event of events) {
    sequence += 1
    await ctx.db.insert('gameEvents', {
      gameId: game._id,
      sequence,
      revision: nextState.revision,
      eventType: event.type,
      privatePayload: toStoredEvent(event),
      logicalTimeMs,
      wallTimeMs,
      controllerKind,
      controllerEpoch,
      enginePlayerId,
    })

    for (const seat of seats) {
      if (seat.originalUserId === null) {
        continue
      }
      const projection = projectDomainEventForSeat(
        event,
        seat.enginePlayerId,
        handOf(previousState, seat.enginePlayerId),
        handOf(nextState, seat.enginePlayerId),
        nextState,
      )
      if (projection === null) {
        continue
      }
      const deliverySequence = (seat.deliveryTail ?? 0) + 1
      await ctx.db.insert('seatEvents', {
        gameId: game._id,
        seatId: seat._id,
        deliverySequence,
        sourceEventSequence: sequence,
        authorizedPayload: projection,
      })
      seat.deliveryTail = deliverySequence
      await ctx.db.patch('gameSeats', seat._id, {
        deliveryTail: deliverySequence,
      })
    }
  }
  return sequence
}

async function writeResultIfFinished(
  ctx: MutationCtx,
  gameId: Id<'games'>,
  state: GameState,
  finishedAt: number,
): Promise<void> {
  if (!isGameFinished(state) || state.phase.kind !== 'finished') {
    return
  }

  const existing = await ctx.db
    .query('gameResults')
    .withIndex('by_game', (q) => q.eq('gameId', gameId))
    .unique()
  if (existing !== null) {
    return
  }

  const publicView = getPublicState(state)
  const seats = await ctx.db
    .query('gameSeats')
    .withIndex('by_game', (q) => q.eq('gameId', gameId))
    .take(6)
  const attribution = await buildSeatAttribution(ctx, gameId, seats)

  const resultId = await ctx.db.insert('gameResults', {
    gameId,
    winnerTeam: state.phase.winningTeamId,
    scoreA: publicView.scores.A,
    scoreB: publicView.scores.B,
    finishedAt,
    rulesetVersion: '1.2',
    participants: seats.map((seat) => {
      const seatAttribution = attribution.get(seat.enginePlayerId)
      return {
        seatIndex: seat.seatIndex,
        enginePlayerId: seat.enginePlayerId,
        teamId: seat.teamId,
        originalUserId: seat.originalUserId,
        controllerKind: seat.controllerKind,
        humanActionCount: seatAttribution?.humanActionCount ?? 0,
        botActionCount: seatAttribution?.botActionCount ?? 0,
        humanEvidence:
          seatAttribution?.humanEvidence ??
          (seat.originalUserId === null ? 'not_applicable' : 'insufficient'),
        segments: seatAttribution?.segments ?? [],
      }
    }),
  })

  for (const seat of seats) {
    if (seat.catchupSessionEpoch != null) {
      await ctx.db.patch('gameSeats', seat._id, { catchupSessionEpoch: null })
    }
    if (seat.originalUserId === null) {
      continue
    }
    await ctx.db.insert('userGameHistory', {
      userId: seat.originalUserId,
      gameId,
      resultId,
      finishedAt,
      teamId: seat.teamId,
      seatIndex: seat.seatIndex,
    })
  }

  const game = await ctx.db.get('games', gameId)
  if (game !== null) {
    await ctx.db.patch('rooms', game.roomId, {
      status: 'finished',
      updatedAt: finishedAt,
    })
  }
}

export async function recordAcceptedTransition(
  ctx: MutationCtx,
  args: {
    game: Doc<'games'>
    previousState?: GameState
    nextState: GameState
    events: readonly DomainEvent[]
    logicalTimeMs: number
    wallTimeMs: number
    controllerKind: ControllerKind
    controllerEpoch: number | null
    enginePlayerId: string | null
  },
): Promise<void> {
  const eventSequence = await appendEvents(
    ctx,
    args.game,
    args.previousState ?? args.nextState,
    args.nextState,
    args.events,
    args.logicalTimeMs,
    args.wallTimeMs,
    args.controllerKind,
    args.controllerEpoch,
    args.enginePlayerId,
  )
  await ctx.db.patch('games', args.game._id, { eventSequence })
}

export async function executeSeatAction(
  ctx: MutationCtx,
  args: {
    game: Doc<'games'>
    seat: Doc<'gameSeats'>
    actionId: string
    expectedPhaseId: number
    expectedRevision: number
    controllerEpoch: number
    expectedController: 'human' | 'bot'
    sessionEpoch?: number
    action: unknown
  },
): Promise<{ status: 'accepted' | 'rejected'; code?: string }> {
  if (args.expectedController === 'human') {
    await requireActiveHumanSession(
      ctx,
      args.game,
      args.seat,
      args.sessionEpoch,
    )
  }
  const actorKey = `player:${args.seat.enginePlayerId}`
  const payloadDigest = digestPayload(args.action)
  const actionType =
    typeof args.action === 'object' &&
    args.action !== null &&
    'type' in args.action
      ? (args.action as { type: string }).type
      : null
  const existing = await ctx.db
    .query('gameActions')
    .withIndex('by_game_actor_action', (q) =>
      q
        .eq('gameId', args.game._id)
        .eq('actorKey', actorKey)
        .eq('actionId', args.actionId),
    )
    .unique()

  if (existing !== null) {
    if (existing.payloadDigest !== payloadDigest) {
      throw appError(
        'ACTION_ID_CONFLICT',
        'That action ID was already used with a different payload.',
      )
    }
    return { status: 'accepted' }
  }

  if (args.game.runState === 'paused') {
    throw appError('GAME_PAUSED', 'The match is paused.')
  }
  if (args.game.runState !== 'running') {
    throw appError('FORBIDDEN', 'This match is not accepting actions.')
  }
  if (args.seat.controllerKind !== args.expectedController) {
    throw appError('NOT_CONTROLLER', 'This seat is not under that control.')
  }
  if (args.seat.controllerEpoch !== args.controllerEpoch) {
    throw appError('STALE_CONTROLLER', 'Seat control has changed.')
  }

  const state = args.game.engineState as GameState
  const samePhaseVote = actionType === 'CAST_VOTE' || actionType === 'VOLUNTEER'
  if (state.phase.phaseId !== args.expectedPhaseId) {
    throw appError('STALE_PHASE', 'The game phase has changed.')
  }
  if (!samePhaseVote && state.revision !== args.expectedRevision) {
    throw appError('STALE_REVISION', 'The game state has changed.')
  }

  const wallNow = Date.now()
  const nowMs = logicalNow(args.game.clock, wallNow)
  const randomWords = createRandomTape()
  const result = applyAction(
    state,
    {
      actionId: args.actionId,
      expectedPhaseId: args.expectedPhaseId,
      actor: { kind: 'player', playerId: args.seat.enginePlayerId },
      action: args.action,
    },
    {
      nowMs,
      randomWords,
    },
  )
  if (!result.ok) {
    return { status: 'rejected', code: result.error.code }
  }
  if (validateInvariants(result.state).length > 0) {
    throw new Error('Engine invariant violation')
  }

  const finished = isGameFinished(result.state)
  await ctx.db.patch('games', args.game._id, {
    engineState: toStoredEngineState(result.state),
    eventSequence: args.game.eventSequence,
    runState: finished ? 'finished' : 'running',
    finishedAt: finished ? wallNow : null,
    clock: finished ? { ...args.game.clock, running: false } : args.game.clock,
  })

  const eventSequence = await appendEvents(
    ctx,
    args.game,
    state,
    result.state,
    result.events,
    nowMs,
    wallNow,
    args.seat.controllerKind,
    args.seat.controllerEpoch,
    args.seat.enginePlayerId,
  )
  await ctx.db.patch('games', args.game._id, { eventSequence })
  await ctx.db.insert('gameActions', {
    gameId: args.game._id,
    actorKey,
    actionId: args.actionId,
    payloadDigest,
    acceptedRevision: result.state.revision,
    receivedAt: wallNow,
    controllerKind: args.seat.controllerKind,
    controllerEpoch: args.seat.controllerEpoch,
    logicalTimeMs: nowMs,
    randomWords,
    command: args.action,
  })

  const updated = await ctx.db.get('games', args.game._id)
  if (updated !== null) {
    await scheduleGameDeadline(ctx, updated)
  }
  await writeResultIfFinished(ctx, args.game._id, result.state, wallNow)
  return { status: 'accepted' }
}

export async function executeTimerExpiry(
  ctx: MutationCtx,
  game: Doc<'games'>,
  expectedPhaseId: number,
): Promise<void> {
  if (game.runState !== 'running' || !game.clock.running) {
    return
  }
  const state = game.engineState as GameState
  if (state.phase.phaseId !== expectedPhaseId) {
    return
  }

  const wallNow = Date.now()
  const nowMs = logicalNow(game.clock, wallNow)
  const deadline = getCurrentDeadline(state)
  if (deadline === null) {
    return
  }
  if (nowMs < deadline.expiresAtMs) {
    await scheduleGameDeadline(ctx, game)
    return
  }

  const actionId = `timer:${game._id}:${expectedPhaseId}:${game.timerGeneration}`
  const randomWords = createRandomTape()
  const result = applyAction(
    state,
    {
      actionId,
      expectedPhaseId,
      actor: { kind: 'system' },
      action: { type: 'TIMER_EXPIRED' },
    },
    { nowMs, randomWords },
  )
  if (!result.ok) {
    return
  }
  if (validateInvariants(result.state).length > 0) {
    throw new Error('Engine invariant violation')
  }

  const finished = isGameFinished(result.state)
  await ctx.db.patch('games', game._id, {
    engineState: toStoredEngineState(result.state),
    runState: finished ? 'finished' : 'running',
    finishedAt: finished ? wallNow : null,
    clock: finished ? { ...game.clock, running: false } : game.clock,
  })
  const eventSequence = await appendEvents(
    ctx,
    game,
    state,
    result.state,
    result.events,
    nowMs,
    wallNow,
    'system',
    null,
    null,
  )
  await ctx.db.patch('games', game._id, { eventSequence })
  await ctx.db.insert('gameActions', {
    gameId: game._id,
    actorKey: 'system',
    actionId,
    payloadDigest: digestPayload({ type: 'TIMER_EXPIRED' }),
    acceptedRevision: result.state.revision,
    receivedAt: wallNow,
    controllerKind: 'system',
    logicalTimeMs: nowMs,
    randomWords,
    command: { type: 'TIMER_EXPIRED' },
  })
  const updated = await ctx.db.get('games', game._id)
  if (updated !== null) {
    await scheduleGameDeadline(ctx, updated)
  }
  await writeResultIfFinished(ctx, game._id, result.state, wallNow)
}

async function requireActiveHumanSession(
  ctx: MutationCtx,
  game: Doc<'games'>,
  seat: Doc<'gameSeats'>,
  sessionEpoch: number | undefined,
): Promise<void> {
  if (sessionEpoch === undefined) {
    throw appError('STALE_CONNECTION', 'This connection is no longer active.')
  }
  if (
    seat.originalUserId === null ||
    seat.controllerKind !== 'human' ||
    seat.connectionState !== 'connected' ||
    seat.activeConnectionEpoch !== sessionEpoch
  ) {
    throw appError('STALE_CONNECTION', 'This connection is no longer active.')
  }
  const lease = await ctx.db
    .query('presenceLeases')
    .withIndex('by_game_seat', (q) =>
      q.eq('gameId', game._id).eq('seatId', seat._id),
    )
    .unique()
  if (
    lease === null ||
    lease.sessionEpoch !== sessionEpoch ||
    lease.state !== 'active' ||
    lease.expiresAt <= Date.now()
  ) {
    throw appError('STALE_CONNECTION', 'This connection is no longer active.')
  }
}

export async function processDueDeadline(
  ctx: MutationCtx,
  game: Doc<'games'>,
): Promise<Doc<'games'>> {
  if (game.runState !== 'running' || !game.clock.running) {
    return game
  }
  const state = game.engineState as GameState
  const deadline = getCurrentDeadline(state)
  if (deadline === null) {
    return game
  }
  const nowMs = logicalNow(game.clock, Date.now())
  if (nowMs < deadline.expiresAtMs) {
    return game
  }
  await executeTimerExpiry(ctx, game, deadline.phaseId)
  return (await ctx.db.get('games', game._id)) ?? game
}
