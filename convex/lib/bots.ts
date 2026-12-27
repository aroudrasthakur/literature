import { getPlayerObservation, type GameState } from '@literature/game-engine'
import { internal } from '../_generated/api'
import type { Doc, Id } from '../_generated/dataModel'
import type { MutationCtx } from '../_generated/server'
import { logicalNow } from './clock'
import { executeSeatAction } from './commands'
import { chooseHeuristicAction } from './heuristic'

const MAX_BOT_ATTEMPTS = 3

function decisionKey(
  gameId: Id<'games'>,
  seat: Doc<'gameSeats'>,
  phaseId: number,
  revision: number,
): string {
  return `${gameId}:${seat._id}:${seat.controllerEpoch}:${phaseId}:${revision}`
}

export async function planBotJobs(
  ctx: MutationCtx,
  gameId: Id<'games'>,
): Promise<void> {
  const game = await ctx.db.get('games', gameId)
  if (game === null || game.runState !== 'running' || !game.clock.running) {
    return
  }

  const state = game.engineState as GameState
  const nowMs = logicalNow(game.clock, Date.now())
  const seats = await ctx.db
    .query('gameSeats')
    .withIndex('by_game', (q) => q.eq('gameId', gameId))
    .take(6)

  for (const seat of seats) {
    if (seat.controllerKind !== 'bot') {
      continue
    }
    const observation = getPlayerObservation(state, seat.enginePlayerId, nowMs)
    if (observation.legalActions.kind === 'none') {
      continue
    }

    const key = decisionKey(gameId, seat, state.phase.phaseId, state.revision)
    const existing = await ctx.db
      .query('botJobs')
      .withIndex('by_decision_key', (q) => q.eq('decisionKey', key))
      .unique()
    if (existing !== null) {
      continue
    }

    const jobId = await ctx.db.insert('botJobs', {
      gameId,
      seatId: seat._id,
      controllerEpoch: seat.controllerEpoch,
      phaseId: state.phase.phaseId,
      revision: state.revision,
      decisionKey: key,
      status: 'pending',
      attempts: 0,
      expiresAt: Date.now() + 60_000,
    })
    await ctx.scheduler.runAfter(0, internal.bots.commitAction, { jobId })
  }
}

export async function commitBotJob(
  ctx: MutationCtx,
  jobId: Id<'botJobs'>,
): Promise<void> {
  const job = await ctx.db.get('botJobs', jobId)
  if (job === null || job.status !== 'pending') {
    return
  }

  await ctx.db.patch('botJobs', job._id, {
    status: 'running',
    attempts: job.attempts + 1,
  })

  const game = await ctx.db.get('games', job.gameId)
  const seat = await ctx.db.get('gameSeats', job.seatId)
  if (
    game === null ||
    seat === null ||
    game.runState !== 'running' ||
    !game.clock.running ||
    seat.controllerKind !== 'bot' ||
    seat.controllerEpoch !== job.controllerEpoch
  ) {
    await ctx.db.patch('botJobs', job._id, { status: 'failed' })
    return
  }

  const state = game.engineState as GameState
  if (state.phase.phaseId !== job.phaseId || state.revision !== job.revision) {
    await ctx.db.patch('botJobs', job._id, { status: 'failed' })
    await planBotJobs(ctx, game._id)
    return
  }

  const observation = getPlayerObservation(
    state,
    seat.enginePlayerId,
    logicalNow(game.clock, Date.now()),
  )
  const action = chooseHeuristicAction(observation)
  if (action === null) {
    await ctx.db.patch('botJobs', job._id, { status: 'completed' })
    return
  }

  let result: { status: 'accepted' | 'rejected'; code?: string }
  try {
    result = await executeSeatAction(ctx, {
      game,
      seat,
      actionId: `bot:${job.decisionKey}`,
      expectedPhaseId: job.phaseId,
      expectedRevision: job.revision,
      controllerEpoch: job.controllerEpoch,
      expectedController: 'bot',
      action,
    })
  } catch {
    await ctx.db.patch('botJobs', job._id, { status: 'failed' })
    await planBotJobs(ctx, game._id)
    return
  }

  if (result.status === 'accepted') {
    await ctx.db.patch('botJobs', job._id, { status: 'completed' })
    await planBotJobs(ctx, game._id)
    return
  }

  const attempts = job.attempts + 1
  await ctx.db.patch('botJobs', job._id, {
    status: attempts >= MAX_BOT_ATTEMPTS ? 'failed' : 'pending',
  })
  if (attempts < MAX_BOT_ATTEMPTS) {
    await ctx.scheduler.runAfter(0, internal.bots.commitAction, {
      jobId: job._id,
    })
  }
}
