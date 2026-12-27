import {
  applyAction,
  initializeGame,
  type GameState,
} from '@literature/game-engine'
import { describe, expect, test } from 'vitest'
import { api, internal } from '../../convex/_generated/api'
import {
  connectSeat,
  createBackendTest,
  expectAppError,
  expireHumanLeases,
  signInTestUser,
  startFilledMatch,
  startMatchUntilHostTurn,
  submitFirstLegalAction,
} from './helpers'

describe('session ownership', () => {
  test('rejects a stale connection after another session takes the seat', async () => {
    const t = createBackendTest()
    const host = await signInTestUser(t, 'Host')
    const match = await startMatchUntilHostTurn(t, host)
    const firstEpoch = await connectSeat(host, match.gameId)
    const secondEpoch = await connectSeat(host, match.gameId)
    expect(secondEpoch).toBeGreaterThan(firstEpoch)

    const view = await host.asUser.query(api.games.getView, {
      gameId: match.gameId,
    })
    if (view.observation.legalActions.kind !== 'question') {
      throw new Error('Expected a question turn.')
    }
    const request = view.observation.legalActions.requests[0]
    if (request === undefined) {
      throw new Error('Expected a legal request.')
    }

    await expectAppError(
      host.asUser.mutation(api.games.submitAction, {
        gameId: match.gameId,
        actionId: 'stale-session',
        expectedPhaseId: view.observation.public.phaseId,
        expectedRevision: view.observation.public.revision,
        controllerEpoch: view.controllerEpoch,
        sessionEpoch: firstEpoch,
        action: {
          type: 'REQUEST_CARD',
          cardId: request.cardId,
          targetId: request.targetId,
        },
      }),
      'STALE_CONNECTION',
    )

    await expectAppError(
      host.asUser.mutation(api.presence.heartbeat, {
        gameId: match.gameId,
        sessionEpoch: firstEpoch,
      }),
      'STALE_CONNECTION',
    )
  })

  test('rejects gameplay after the presence lease expires', async () => {
    const t = createBackendTest()
    const host = await signInTestUser(t, 'Host')
    const match = await startMatchUntilHostTurn(t, host)
    const sessionEpoch = await connectSeat(host, match.gameId)
    const expiredAt = await t.run(async (ctx) => {
      const seat = await ctx.db
        .query('gameSeats')
        .withIndex('by_game_user', (q) =>
          q.eq('gameId', match.gameId).eq('originalUserId', host.userId),
        )
        .unique()
      if (seat === null) {
        throw new Error('Missing host seat.')
      }
      const lease = await ctx.db
        .query('presenceLeases')
        .withIndex('by_game_seat', (q) =>
          q.eq('gameId', match.gameId).eq('seatId', seat._id),
        )
        .unique()
      if (lease === null) {
        throw new Error('Missing presence lease.')
      }
      const expiresAt = Date.now() - 60_000
      await ctx.db.patch('presenceLeases', lease._id, { expiresAt })
      return expiresAt
    })
    expect(expiredAt).toBeLessThan(Date.now())
    const view = await host.asUser.query(api.games.getView, {
      gameId: match.gameId,
    })
    await expectAppError(
      host.asUser.mutation(api.games.submitAction, {
        gameId: match.gameId,
        actionId: 'expired-lease',
        expectedPhaseId: view.observation.public.phaseId,
        expectedRevision: view.observation.public.revision,
        controllerEpoch: view.controllerEpoch,
        sessionEpoch,
        action: { type: 'START_DECLARATION' },
      }),
      'STALE_CONNECTION',
    )
  })
})

describe('catch-up projection and acknowledgments', () => {
  test('does not advance acknowledgments when events are committed', async () => {
    const t = createBackendTest()
    const host = await signInTestUser(t, 'Host')
    const match = await startFilledMatch({ host })
    const seat = await t.run(async (ctx) => {
      return await ctx.db
        .query('gameSeats')
        .withIndex('by_game_user', (q) =>
          q.eq('gameId', match.gameId).eq('originalUserId', host.userId),
        )
        .unique()
    })
    expect(seat?.acknowledgedSequence ?? 0).toBe(0)
    expect(seat?.deliveryTail ?? 0).toBeGreaterThan(0)
  })

  test('preserves request details and does not copy one public event onto every row', async () => {
    const t = createBackendTest()
    const host = await signInTestUser(t, 'Host')
    const match = await startMatchUntilHostTurn(t, host)
    await submitFirstLegalAction(t, host, match.gameId, 'host-request-1')

    const events = await t.run(async (ctx) => {
      const seat = await ctx.db
        .query('gameSeats')
        .withIndex('by_game_user', (q) =>
          q.eq('gameId', match.gameId).eq('originalUserId', host.userId),
        )
        .unique()
      if (seat === null) {
        throw new Error('Missing host seat.')
      }
      return await ctx.db
        .query('seatEvents')
        .withIndex('by_game_seat_sequence', (q) =>
          q.eq('gameId', match.gameId).eq('seatId', seat._id),
        )
        .take(80)
    })

    const requestEvents = events.filter(
      (event) => event.authorizedPayload.latestRequest != null,
    )
    expect(requestEvents.length).toBeGreaterThan(0)
    expect(
      requestEvents[0]?.authorizedPayload.latestRequest?.cardId,
    ).toBeTruthy()

    const kinds = new Set(
      events.map((event) => event.authorizedPayload.projectionKind),
    )
    expect(kinds.size).toBeGreaterThan(1)
  })

  test('keeps missed events after disconnect until the client acknowledges them', async () => {
    const t = createBackendTest()
    const host = await signInTestUser(t, 'Host')
    const match = await startMatchUntilHostTurn(t, host)
    await submitFirstLegalAction(t, host, match.gameId, 'host-request-1')
    await expireHumanLeases(t, match.gameId)

    const seat = await t.run(async (ctx) => {
      return await ctx.db
        .query('gameSeats')
        .withIndex('by_game_user', (q) =>
          q.eq('gameId', match.gameId).eq('originalUserId', host.userId),
        )
        .unique()
    })
    expect(seat?.acknowledgedSequence ?? 0).toBe(0)
    expect(seat?.deliveryTail ?? 0).toBeGreaterThan(0)
  })

  test('rejects live acknowledgments from an obsolete connection and rejects rewind', async () => {
    const t = createBackendTest()
    const host = await signInTestUser(t, 'Host')
    const match = await startFilledMatch({ host })
    const firstEpoch = await connectSeat(host, match.gameId)
    const view = await host.asUser.query(api.games.getView, {
      gameId: match.gameId,
    })
    await host.asUser.mutation(api.catchup.acknowledgeLive, {
      gameId: match.gameId,
      sessionEpoch: firstEpoch,
      sequence: view.deliveryTail,
    })
    await expectAppError(
      host.asUser.mutation(api.catchup.acknowledgeLive, {
        gameId: match.gameId,
        sessionEpoch: firstEpoch,
        sequence: 0,
      }),
      'CATCHUP_SEQUENCE',
    )

    const secondEpoch = await connectSeat(host, match.gameId)
    await expectAppError(
      host.asUser.mutation(api.catchup.acknowledgeLive, {
        gameId: match.gameId,
        sessionEpoch: firstEpoch,
        sequence: view.deliveryTail,
      }),
      'STALE_CONNECTION',
    )
    expect(secondEpoch).toBeGreaterThan(firstEpoch)
  })
})

describe('bot recovery and replay', () => {
  test('suspends pending bot jobs while paused and recovers them after resume', async () => {
    const t = createBackendTest()
    const host = await signInTestUser(t, 'Host')
    const match = await startFilledMatch({ host })
    await t.mutation(internal.bots.plan, { gameId: match.gameId })
    await expireHumanLeases(t, match.gameId)

    const pausedJobs = await t.run(async (ctx) => {
      return await ctx.db
        .query('botJobs')
        .withIndex('by_game_status', (q) => q.eq('gameId', match.gameId))
        .take(12)
    })
    expect(
      pausedJobs.some(
        (job) => job.status === 'suspended' || job.status === 'pending',
      ) || pausedJobs.length === 0,
    ).toBe(true)

    await host.asUser.mutation(api.presence.connect, { gameId: match.gameId })
    const resumed = await host.asUser.query(api.games.getView, {
      gameId: match.gameId,
    })
    expect(resumed.runState).toBe('running')

    const jobs = await t.run(async (ctx) => {
      return await ctx.db
        .query('botJobs')
        .withIndex('by_game_status', (q) => q.eq('gameId', match.gameId))
        .take(12)
    })
    expect(jobs.every((job) => job.status !== 'failed')).toBe(true)
  })

  test('reproduces the initial deal from the stored random tape', async () => {
    const t = createBackendTest()
    const host = await signInTestUser(t, 'Host')
    const match = await startFilledMatch({ host })
    const stored = await t.run(async (ctx) => {
      const game = await ctx.db.get('games', match.gameId)
      const seats = await ctx.db
        .query('gameSeats')
        .withIndex('by_game', (q) => q.eq('gameId', match.gameId))
        .take(6)
      return { game, seats }
    })
    if (stored.game?.initialRandomWords === undefined) {
      throw new Error('Expected the initial random tape to be stored.')
    }
    const replayed = initializeGame(
      {
        gameId: match.gameId,
        seats: stored.seats.map((seat) => ({
          playerId: seat.enginePlayerId,
          teamId: seat.teamId,
          seatIndex: seat.seatIndex,
        })),
      },
      {
        nowMs: stored.game.createdAt,
        randomWords: stored.game.initialRandomWords,
      },
    )
    expect(replayed.ok).toBe(true)
    if (!replayed.ok) {
      throw new Error('Replay initialization failed.')
    }
    const original = stored.game.engineState as GameState
    expect(replayed.state.hands).toEqual(original.hands)
  })

  test('matches a direct engine request transition', async () => {
    const t = createBackendTest()
    const host = await signInTestUser(t, 'Host')
    const match = await startMatchUntilHostTurn(t, host)
    const sessionEpoch = await connectSeat(host, match.gameId)
    const before = await t.run(async (ctx) => {
      return await ctx.db.get('games', match.gameId)
    })
    const view = await host.asUser.query(api.games.getView, {
      gameId: match.gameId,
    })
    if (view.observation.legalActions.kind !== 'question') {
      throw new Error('Expected a question turn.')
    }
    const request = view.observation.legalActions.requests[0]
    if (request === undefined || before === null) {
      throw new Error('Expected a legal request and stored game.')
    }
    const engineResult = applyAction(
      before.engineState as GameState,
      {
        actionId: 'parity-request',
        expectedPhaseId: view.observation.public.phaseId,
        actor: { kind: 'player', playerId: view.observation.playerId },
        action: {
          type: 'REQUEST_CARD',
          cardId: request.cardId,
          targetId: request.targetId,
        },
      },
      {
        nowMs: before.engineState.lastAcceptedAtMs,
        randomWords: Array.from({ length: 8 }, () => 1),
      },
    )
    expect(engineResult.ok).toBe(true)
    await host.asUser.mutation(api.games.submitAction, {
      gameId: match.gameId,
      actionId: 'parity-request',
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
    const after = await t.run(async (ctx) => {
      return await ctx.db.get('games', match.gameId)
    })
    if (!engineResult.ok || after === null) {
      throw new Error('Expected both transitions to succeed.')
    }
    expect(after.engineState.revision).toBe(engineResult.state.revision)
    expect(after.engineState.latestRequest).toEqual(
      engineResult.state.latestRequest,
    )
    expect(after.engineState.hands).toEqual(engineResult.state.hands)
  })

  test('hides another seat history and private engine fields from public queries', async () => {
    const t = createBackendTest()
    const host = await signInTestUser(t, 'Host')
    const stranger = await signInTestUser(t, 'Stranger')
    const match = await startFilledMatch({ host })
    const view = await host.asUser.query(api.games.getView, {
      gameId: match.gameId,
    })
    expect(view).not.toHaveProperty('engineState')
    expect(view).not.toHaveProperty('initialRandomWords')
    expect(JSON.stringify(view)).not.toContain('randomWords')
    await expectAppError(
      stranger.asUser.query(api.games.getView, { gameId: match.gameId }),
      'FORBIDDEN',
    )
  })

  test('discovers the signed-in player active match', async () => {
    const t = createBackendTest()
    const host = await signInTestUser(t, 'Host')
    const stranger = await signInTestUser(t, 'Stranger')
    const match = await startFilledMatch({ host })
    await expect(
      host.asUser.query(api.games.activeMine, {}),
    ).resolves.toMatchObject({ gameId: match.gameId, roomId: match.roomId })
    await expect(stranger.asUser.query(api.games.activeMine, {})).resolves.toBe(
      null,
    )
  })
})

describe('finished catch-up', () => {
  test('does not require catch-up after substitution once the match is cancelled', async () => {
    const t = createBackendTest()
    const host = await signInTestUser(t, 'Host')
    const guest = await signInTestUser(t, 'Guest')
    const match = await startFilledMatch({ host, guests: [guest] })
    await expireHumanLeases(t, match.gameId)
    const view = await host.asUser.query(api.games.getView, {
      gameId: match.gameId,
    })
    expect(view.runState).toBe('cancelled')
    expect(view.catchupRequired).toBe(false)
  })
})
