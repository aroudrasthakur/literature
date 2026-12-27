import { getPlayerObservation, type GameState } from '@literature/game-engine'
import { internal } from '../_generated/api'
import type { Doc, Id } from '../_generated/dataModel'
import type { MutationCtx } from '../_generated/server'
import { logicalNow } from './clock'
import { executeSeatAction } from './commands'
import { chooseHeuristicAction } from './heuristic'

const MAX_BOT_ATTEMPTS = 3
const JOB_TTL_MS = 60_000

function decisionKey(
  gameId: Id<'games'>,
  seat: Doc<'gameSeats'>,
  phaseId: number,
  revision: number,
): string {
  return `${gameId}:${seat._id}:${seat.controllerEpoch}:${phaseId}:${revision}`
}

function isActiveStatus(status: Doc<'botJobs'>['status']): boolean {
  return (
    status === 'pending' ||
    status === 'running' ||
    status === 'suspended' ||
    status === 'completed'
  )
}

export async function suspendBotJobs(
  ctx: MutationCtx,
  gameId: Id<'games'>,
): Promise<void> {
  const jobs = await ctx.db
    .query('botJobs')
    .withIndex('by_game_status', (q) => q.eq('gameId', gameId))
    .take(24)
  for (const job of jobs) {
    if (job.status === 'pending' || job.status === 'running') {
      await ctx.db.patch('botJobs', job._id, { status: 'suspended' })
    }
  }
}

export async function resumeSuspendedBotJobs(
  ctx: MutationCtx,
  gameId: Id<'games'>,
): Promise<void> {
  const game = await ctx.db.get('games', gameId)
  if (game === null || game.runState !== 'running' || !game.clock.running) {
    return
  }
  const state = game.engineState as GameState
  const jobs = await ctx.db
    .query('botJobs')
    .withIndex('by_game_status', (q) =>
      q.eq('gameId', gameId).eq('status', 'suspended'),
    )
    .take(12)
  for (const job of jobs) {
    const seat = await ctx.db.get('gameSeats', job.seatId)
    const stillValid =
      seat !== null &&
      seat.controllerKind === 'bot' &&
      seat.controllerEpoch === job.controllerEpoch &&
      state.phase.phaseId === job.phaseId &&
      state.revision === job.revision &&
      job.expiresAt > Date.now()
    if (!stillValid) {
      await ctx.db.patch('botJobs', job._id, { status: 'stale' })
      continue
    }
    await ctx.db.patch('botJobs', job._id, {
      status: 'pending',
      expiresAt: Date.now() + JOB_TTL_MS,
    })
    await ctx.scheduler.runAfter(0, internal.bots.commitAction, {
      jobId: job._id,
    })
  }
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
    if (existing !== null && isActiveStatus(existing.status)) {
      continue
    }
    if (existing !== null && existing.status === 'terminal_failure') {
      continue
    }
    if (existing !== null) {
      await ctx.db.patch('botJobs', existing._id, {
        status: 'pending',
        attempts: 0,
        expiresAt: Date.now() + JOB_TTL_MS,
      })
      await ctx.scheduler.runAfter(0, internal.bots.commitAction, {
        jobId: existing._id,
      })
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
      expiresAt: Date.now() + JOB_TTL_MS,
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

  if (job.expiresAt <= Date.now()) {
    await ctx.db.patch('botJobs', job._id, { status: 'stale' })
    return
  }

  await ctx.db.patch('botJobs', job._id, {
    status: 'running',
    attempts: job.attempts + 1,
  })

  const game = await ctx.db.get('games', job.gameId)
  const seat = await ctx.db.get('gameSeats', job.seatId)
  if (game === null || seat === null) {
    await ctx.db.patch('botJobs', job._id, { status: 'stale' })
    return
  }
  if (game.runState === 'paused' || !game.clock.running) {
    await ctx.db.patch('botJobs', job._id, { status: 'suspended' })
    return
  }
  if (
    game.runState !== 'running' ||
    seat.controllerKind !== 'bot' ||
    seat.controllerEpoch !== job.controllerEpoch
  ) {
    await ctx.db.patch('botJobs', job._id, { status: 'stale' })
    return
  }

  const state = game.engineState as GameState
  if (state.phase.phaseId !== job.phaseId || state.revision !== job.revision) {
    await ctx.db.patch('botJobs', job._id, { status: 'stale' })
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

  const result = await executeSeatAction(ctx, {
    game,
    seat,
    actionId: `bot:${job.decisionKey}`,
    expectedPhaseId: job.phaseId,
    expectedRevision: job.revision,
    controllerEpoch: job.controllerEpoch,
    expectedController: 'bot',
    action,
  })

  if (result.status === 'accepted') {
    await ctx.db.patch('botJobs', job._id, { status: 'completed' })
    await planBotJobs(ctx, game._id)
    return
  }

  const attempts = job.attempts + 1
  if (attempts >= MAX_BOT_ATTEMPTS) {
    await ctx.db.patch('botJobs', job._id, { status: 'terminal_failure' })
    return
  }
  await ctx.db.patch('botJobs', job._id, { status: 'pending' })
  await ctx.scheduler.runAfter(0, internal.bots.commitAction, {
    jobId: job._id,
  })
}
