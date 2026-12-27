import { describe, expect, test } from 'vitest'
import { api } from '../../convex/_generated/api'
import {
  createBackendTest,
  expireGraceNow,
  expireHumanLeases,
  signInTestUser,
  startFilledMatch,
} from './helpers'

describe('presence', () => {
  test('pauses on the first disconnect and resumes if the player returns in grace', async () => {
    const t = createBackendTest()
    const host = await signInTestUser(t, 'Host')
    const match = await startFilledMatch({ host })

    await expireHumanLeases(t, match.gameId)

    const paused = await host.asUser.query(api.games.getView, {
      gameId: match.gameId,
    })
    expect(paused.runState).toBe('paused')
    expect(paused.connectionState).toBe('disconnected')
    expect(paused.clock.running).toBe(false)
    expect(paused.graceUsed).toBe(true)

    await host.asUser.mutation(api.presence.connect, { gameId: match.gameId })
    const resumed = await host.asUser.query(api.games.getView, {
      gameId: match.gameId,
    })
    expect(resumed.runState).toBe('running')
    expect(resumed.connectionState).toBe('connected')
    expect(resumed.clock.running).toBe(true)
  })

  test('substitutes a bot after grace expires', async () => {
    const t = createBackendTest()
    const host = await signInTestUser(t, 'Host')
    const match = await startFilledMatch({ host })

    await expireHumanLeases(t, match.gameId)
    await expireGraceNow(t, match.gameId)

    const view = await host.asUser.query(api.games.getView, {
      gameId: match.gameId,
    })
    expect(view.runState === 'running' || view.runState === 'finished').toBe(
      true,
    )
    expect(view.catchupRequired).toBe(true)
  })

  test('cancels immediately when a second human disconnects', async () => {
    const t = createBackendTest()
    const host = await signInTestUser(t, 'Host')
    const guest = await signInTestUser(t, 'Guest')
    const match = await startFilledMatch({ host, guests: [guest] })

    await expireHumanLeases(t, match.gameId)

    const game = await t.run(async (ctx) => {
      return await ctx.db.get('games', match.gameId)
    })
    expect(game?.runState).toBe('cancelled')

    const room = await t.run(async (ctx) => {
      return await ctx.db.get('rooms', match.roomId)
    })
    expect(room?.status).toBe('closed')
  })
})
