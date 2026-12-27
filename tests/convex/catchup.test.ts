import { describe, expect, test } from 'vitest'
import { api, internal } from '../../convex/_generated/api'
import {
  createBackendTest,
  expectAppError,
  expireGraceNow,
  expireHumanLeases,
  signInTestUser,
  startMatchUntilHostTurn,
  submitFirstLegalAction,
} from './helpers'

describe('catch-up', () => {
  test('returns missed events one at a time and rejects skipped acknowledgments', async () => {
    const t = createBackendTest()
    const host = await signInTestUser(t, 'Host')
    const match = await startMatchUntilHostTurn(t, host)
    await submitFirstLegalAction(t, host, match.gameId, 'host-request-1')

    await expireHumanLeases(t, match.gameId)
    await expireGraceNow(t, match.gameId)
    await t.mutation(internal.bots.plan, { gameId: match.gameId })
    const pending = await t.run(async (ctx) => {
      return await ctx.db
        .query('botJobs')
        .withIndex('by_game_status', (q) =>
          q.eq('gameId', match.gameId).eq('status', 'pending'),
        )
        .take(1)
    })
    if (pending[0] !== undefined) {
      await t.mutation(internal.bots.commitAction, { jobId: pending[0]._id })
    }

    const session = await host.asUser.mutation(api.presence.connect, {
      gameId: match.gameId,
    })
    const first = await host.asUser.query(api.catchup.getNext, {
      gameId: match.gameId,
      sessionEpoch: session.sessionEpoch,
    })
    expect(first.status).toBe('event')
    if (first.status !== 'event') {
      throw new Error('Expected a missed catch-up event.')
    }

    await expectAppError(
      host.asUser.mutation(api.catchup.acknowledge, {
        gameId: match.gameId,
        sessionEpoch: session.sessionEpoch,
        sequence: first.sequence + 1,
      }),
      'CATCHUP_SEQUENCE',
    )

    await host.asUser.mutation(api.catchup.acknowledge, {
      gameId: match.gameId,
      sessionEpoch: session.sessionEpoch,
      sequence: first.sequence,
    })
    const second = await host.asUser.query(api.catchup.getNext, {
      gameId: match.gameId,
      sessionEpoch: session.sessionEpoch,
    })
    expect(second.status === 'event' || second.status === 'caught_up').toBe(
      true,
    )
    if (second.status === 'event') {
      expect(second.sequence).toBe(first.sequence + 1)
    }
  })

  test('returns control only after every missed event is acknowledged', async () => {
    const t = createBackendTest()
    const host = await signInTestUser(t, 'Host')
    const match = await startMatchUntilHostTurn(t, host)
    await submitFirstLegalAction(t, host, match.gameId, 'host-request-1')

    await expireHumanLeases(t, match.gameId)
    await expireGraceNow(t, match.gameId)
    await t.mutation(internal.bots.plan, { gameId: match.gameId })
    const pending = await t.run(async (ctx) => {
      return await ctx.db
        .query('botJobs')
        .withIndex('by_game_status', (q) =>
          q.eq('gameId', match.gameId).eq('status', 'pending'),
        )
        .take(1)
    })
    if (pending[0] !== undefined) {
      await t.mutation(internal.bots.commitAction, { jobId: pending[0]._id })
    }

    const session = await host.asUser.mutation(api.presence.connect, {
      gameId: match.gameId,
    })
    await expect(
      host.asUser.mutation(api.catchup.complete, {
        gameId: match.gameId,
        sessionEpoch: session.sessionEpoch,
      }),
    ).resolves.toEqual({ status: 'behind' })

    for (let step = 0; step < 200; step += 1) {
      const next = await host.asUser.query(api.catchup.getNext, {
        gameId: match.gameId,
        sessionEpoch: session.sessionEpoch,
      })
      if (next.status !== 'event') {
        break
      }
      await host.asUser.mutation(api.catchup.acknowledge, {
        gameId: match.gameId,
        sessionEpoch: session.sessionEpoch,
        sequence: next.sequence,
      })
    }

    const completed = await host.asUser.mutation(api.catchup.complete, {
      gameId: match.gameId,
      sessionEpoch: session.sessionEpoch,
    })
    expect(
      completed.status === 'reclaimed' || completed.status === 'finished',
    ).toBe(true)
  })
})
