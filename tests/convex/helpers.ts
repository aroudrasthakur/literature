import { getCurrentDeadline, type GameState } from '@literature/game-engine'
import {
  registerEmail,
  registerResendStub,
} from '@convex-dev/auth/components/email/test'
import { registerPassword } from '@convex-dev/auth/components/password/test'
import { registerCore, sessionIdentity } from '@convex-dev/auth/test'
import rateLimiter from '@convex-dev/rate-limiter/test'
import { convexTest, type TestConvex } from 'convex-test'
import { ConvexError } from 'convex/values'
import { api, components, internal } from '../../convex/_generated/api'
import type { Id } from '../../convex/_generated/dataModel'
import type { AppErrorCode } from '../../convex/lib/errors'
import schema from '../../convex/schema'
import { modules } from './setup'

const SESSION_TTL = {
  accessTokenTtlSeconds: 60,
  refreshInactivityTimeoutSeconds: 30 * 24 * 60 * 60,
  sessionMaxLifetimeSeconds: 30 * 24 * 60 * 60,
}

export type BackendTest = TestConvex<typeof schema>
export type SignedInUser = {
  userId: Id<'users'>
  asUser: ReturnType<BackendTest['withIdentity']>
}

export function createBackendTest(): BackendTest {
  const t = convexTest(schema, modules)
  registerCore(t)
  registerPassword(t)
  registerEmail(t)
  registerResendStub(t)
  rateLimiter.register(t)
  return t
}

export async function signInTestUser(
  t: BackendTest,
  displayName: string,
): Promise<SignedInUser> {
  const userId = await t.mutation(internal.users.createUser, {
    method: { name: 'emailPassword', profile: {} },
  })
  await t.run(async (ctx) => {
    await ctx.db.patch('users', userId, { displayName })
  })

  const tokens = await t.mutation(
    components.auth.public._internal_dangerous_signIn,
    {
      claims: { method: 'emailPassword', profile: {} },
      componentPath: 'authTest',
      userId,
      ...SESSION_TTL,
    },
  )

  return {
    userId,
    asUser: t.withIdentity(sessionIdentity(tokens)),
  }
}

export async function expectAppError(
  promise: Promise<unknown>,
  code: AppErrorCode,
): Promise<void> {
  try {
    await promise
  } catch (error) {
    if (error instanceof ConvexError) {
      const data = error.data as { code?: string }
      if (data.code === code) {
        return
      }
    }
    throw error
  }
  throw new Error(`Expected ${code} to be thrown.`)
}

export async function runPendingBotJobs(
  t: BackendTest,
  gameId: Id<'games'>,
): Promise<void> {
  for (let step = 0; step < 80; step += 1) {
    await t.mutation(internal.bots.plan, { gameId })
    const pending = await t.run(async (ctx) => {
      return await ctx.db
        .query('botJobs')
        .withIndex('by_game_status', (q) =>
          q.eq('gameId', gameId).eq('status', 'pending'),
        )
        .take(6)
    })
    if (pending.length === 0) {
      return
    }
    for (const job of pending) {
      await t.mutation(internal.bots.commitAction, { jobId: job._id })
    }
  }
  throw new Error('Bot jobs did not settle.')
}

export async function startFilledMatch(options: {
  host: SignedInUser
  guests?: SignedInUser[]
}): Promise<{
  roomId: Id<'rooms'>
  gameId: Id<'games'>
  code: string
}> {
  const guests = options.guests ?? []
  const created = await options.host.asUser.mutation(api.rooms.create, {})
  for (const guest of guests) {
    await guest.asUser.mutation(api.rooms.joinByCode, { code: created.code })
  }

  const occupied = 1 + guests.length
  for (let index = occupied; index < 6; index += 1) {
    await options.host.asUser.mutation(api.rooms.addBot, {
      roomId: created.roomId,
      difficulty: 50,
    })
  }

  await options.host.asUser.mutation(api.rooms.setReady, {
    roomId: created.roomId,
    ready: true,
  })
  for (const guest of guests) {
    await guest.asUser.mutation(api.rooms.setReady, {
      roomId: created.roomId,
      ready: true,
    })
  }

  const started = await options.host.asUser.mutation(api.rooms.startGame, {
    roomId: created.roomId,
  })
  return { roomId: created.roomId, gameId: started.gameId, code: created.code }
}

export async function startMatchUntilHostTurn(
  t: BackendTest,
  host: SignedInUser,
): Promise<{
  roomId: Id<'rooms'>
  gameId: Id<'games'>
  code: string
}> {
  for (let attempt = 0; attempt < 48; attempt += 1) {
    const match = await startFilledMatch({ host })
    try {
      await waitForQuestionTurn(t, host, match.gameId)
      return match
    } catch {
      continue
    }
  }
  throw new Error('The host never received a question turn.')
}

export async function connectSeat(
  user: SignedInUser,
  gameId: Id<'games'>,
): Promise<number> {
  const session = await user.asUser.mutation(api.presence.connect, { gameId })
  return session.sessionEpoch
}

export async function waitForQuestionTurn(
  t: BackendTest,
  user: SignedInUser,
  gameId: Id<'games'>,
): Promise<void> {
  for (let step = 0; step < 80; step += 1) {
    const view = await user.asUser.query(api.games.getView, { gameId })
    if (view.runState === 'finished' || view.runState === 'cancelled') {
      throw new Error('The match ended before the player received a turn.')
    }
    if (
      view.observation.legalActions.kind === 'question' &&
      view.observation.legalActions.requests.length > 0
    ) {
      return
    }

    await t.mutation(internal.bots.plan, { gameId })
    const pending = await t.run(async (ctx) => {
      return await ctx.db
        .query('botJobs')
        .withIndex('by_game_status', (q) =>
          q.eq('gameId', gameId).eq('status', 'pending'),
        )
        .take(1)
    })
    const job = pending[0]
    if (job === undefined) {
      throw new Error('No bot action is available while waiting for a turn.')
    }
    await t.mutation(internal.bots.commitAction, { jobId: job._id })
  }
  throw new Error('The signed-in player never received a question turn.')
}

export async function submitFirstLegalAction(
  t: BackendTest,
  user: SignedInUser,
  gameId: Id<'games'>,
  actionId: string,
): Promise<void> {
  await waitForQuestionTurn(t, user, gameId)
  const sessionEpoch = await connectSeat(user, gameId)
  const view = await user.asUser.query(api.games.getView, { gameId })
  if (view.observation.legalActions.kind !== 'question') {
    throw new Error('The signed-in player cannot act in the current phase.')
  }
  const request = view.observation.legalActions.requests[0]
  if (request === undefined) {
    throw new Error('No legal request is available.')
  }
  await user.asUser.mutation(api.games.submitAction, {
    gameId,
    actionId,
    expectedPhaseId: view.observation.public.phaseId,
    expectedRevision: view.observation.public.revision,
    controllerEpoch: view.controllerEpoch,
    sessionEpoch,
    action: {
      type: 'REQUEST_CARD',
      cardId: request.cardId,
      targetId: request.targetId,
    },
  })
}

export async function expireHumanLeases(
  t: BackendTest,
  gameId: Id<'games'>,
): Promise<void> {
  const leases = await t.run(async (ctx) => {
    const seats = await ctx.db
      .query('gameSeats')
      .withIndex('by_game', (q) => q.eq('gameId', gameId))
      .take(6)
    const active = []
    for (const seat of seats) {
      if (seat.originalUserId === null) {
        continue
      }
      const lease = await ctx.db
        .query('presenceLeases')
        .withIndex('by_game_seat', (q) =>
          q.eq('gameId', gameId).eq('seatId', seat._id),
        )
        .unique()
      if (lease !== null && lease.state === 'active') {
        await ctx.db.patch('presenceLeases', lease._id, {
          expiresAt: Date.now() - 1,
        })
        active.push({
          seatId: seat._id,
          sessionEpoch: lease.sessionEpoch,
        })
      }
    }
    return active
  })

  for (const lease of leases) {
    await t.mutation(internal.presence.expireLease, {
      gameId,
      seatId: lease.seatId,
      sessionEpoch: lease.sessionEpoch,
    })
  }
}

export async function expireGraceNow(
  t: BackendTest,
  gameId: Id<'games'>,
): Promise<void> {
  const pauseGeneration = await t.run(async (ctx) => {
    const game = await ctx.db.get('games', gameId)
    if (game === null) {
      throw new Error('Game not found.')
    }
    await ctx.db.patch('games', gameId, { graceExpiresAt: Date.now() - 1 })
    return game.pauseGeneration
  })
  await t.mutation(internal.presence.expireGrace, {
    gameId,
    pauseGeneration,
  })
}

export async function runBotsUntilSeatBotAction(
  t: BackendTest,
  gameId: Id<'games'>,
  enginePlayerId: string,
): Promise<void> {
  for (let step = 0; step < 80; step += 1) {
    const acted = await t.run(async (ctx) => {
      const events = await ctx.db
        .query('gameEvents')
        .withIndex('by_game_sequence', (q) => q.eq('gameId', gameId))
        .take(200)
      return events.some(
        (event) =>
          event.enginePlayerId === enginePlayerId &&
          event.controllerKind === 'bot',
      )
    })
    if (acted) {
      return
    }

    const game = await t.run(async (ctx) => {
      return await ctx.db.get('games', gameId)
    })
    if (game?.runState === 'finished' || game?.runState === 'cancelled') {
      throw new Error('The match ended before the substitute bot acted.')
    }

    await t.mutation(internal.bots.plan, { gameId })
    const pending = await t.run(async (ctx) => {
      return await ctx.db
        .query('botJobs')
        .withIndex('by_game_status', (q) =>
          q.eq('gameId', gameId).eq('status', 'pending'),
        )
        .take(1)
    })
    if (pending[0] !== undefined) {
      await t.mutation(internal.bots.commitAction, { jobId: pending[0]._id })
      continue
    }

    if (game === null) {
      throw new Error('Game disappeared.')
    }
    await t.run(async (ctx) => {
      const deadline = getCurrentDeadline(game.engineState as GameState)
      if (deadline === null) {
        return
      }
      await ctx.db.patch('games', gameId, {
        clock: {
          ...game.clock,
          logicalAnchorMs: deadline.expiresAtMs,
          wallAnchorMs: Date.now(),
        },
      })
    })
    const timed = await t.run(async (ctx) => {
      return await ctx.db.get('games', gameId)
    })
    if (timed === null) {
      throw new Error('Game disappeared.')
    }
    await t.mutation(internal.timers.expirePhase, {
      gameId,
      expectedPhaseId: timed.engineState.phase.phaseId,
      timerGeneration: timed.timerGeneration,
    })
  }
  throw new Error('The substitute bot never acted.')
}

export async function finishMatchWithBots(
  t: BackendTest,
  gameId: Id<'games'>,
): Promise<void> {
  for (let step = 0; step < 400; step += 1) {
    const game = await t.run(async (ctx) => {
      return await ctx.db.get('games', gameId)
    })
    if (game?.runState === 'finished') {
      return
    }
    await runPendingBotJobs(t, gameId)
    const afterBots = await t.run(async (ctx) => {
      return await ctx.db.get('games', gameId)
    })
    if (afterBots?.runState === 'finished') {
      return
    }
    if (afterBots === null) {
      throw new Error('Game disappeared.')
    }
    await t.run(async (ctx) => {
      const deadline = getCurrentDeadline(afterBots.engineState as GameState)
      if (deadline === null) {
        return
      }
      await ctx.db.patch('games', gameId, {
        clock: {
          ...afterBots.clock,
          logicalAnchorMs: deadline.expiresAtMs,
          wallAnchorMs: Date.now(),
        },
      })
    })
    const timed = await t.run(async (ctx) => {
      return await ctx.db.get('games', gameId)
    })
    if (timed === null) {
      throw new Error('Game disappeared.')
    }
    await t.mutation(internal.timers.expirePhase, {
      gameId,
      expectedPhaseId: timed.engineState.phase.phaseId,
      timerGeneration: timed.timerGeneration,
    })
  }
  throw new Error('The match did not finish.')
}
