import { describe, expect, test } from 'vitest'
import { api } from '../../convex/_generated/api'
import {
  connectSeat,
  createBackendTest,
  expectAppError,
  expireGraceNow,
  expireHumanLeases,
  finishMatchWithBots,
  runBotsUntilSeatBotAction,
  signInTestUser,
  startFilledMatch,
  startMatchUntilHostTurn,
} from './helpers'

describe('results', () => {
  test('returns no result before the match finishes and hides results from nonparticipants', async () => {
    const t = createBackendTest()
    const host = await signInTestUser(t, 'Host')
    const stranger = await signInTestUser(t, 'Stranger')
    const match = await startFilledMatch({ host })

    await expect(
      host.asUser.query(api.results.get, { gameId: match.gameId }),
    ).resolves.toBeNull()
    await expectAppError(
      stranger.asUser.query(api.results.get, { gameId: match.gameId }),
      'FORBIDDEN',
    )
  })

  test('records human and substitute-bot segments after the match finishes', async () => {
    const t = createBackendTest()
    const host = await signInTestUser(t, 'Host')

    const match = await startMatchUntilHostTurn(t, host)
    const sessionEpoch = await connectSeat(host, match.gameId)
    const view = await host.asUser.query(api.games.getView, {
      gameId: match.gameId,
    })
    // Starting a declaration keeps the turn on this seat, so the substitute
    // bot is guaranteed the next action.
    const submitted = await host.asUser.mutation(api.games.submitAction, {
      gameId: match.gameId,
      actionId: 'host-declaration',
      expectedPhaseId: view.observation.public.phaseId,
      expectedRevision: view.observation.public.revision,
      controllerEpoch: view.controllerEpoch,
      sessionEpoch,
      action: { type: 'START_DECLARATION' },
    })
    expect(submitted.status).toBe('accepted')
    await expireHumanLeases(t, match.gameId)
    await expireGraceNow(t, match.gameId)
    await runBotsUntilSeatBotAction(t, match.gameId, 'A1')
    await finishMatchWithBots(t, match.gameId)

    const result = await host.asUser.query(api.results.get, {
      gameId: match.gameId,
    })
    expect(result).not.toBeNull()
    const hostSeat = result?.participants.find(
      (participant) => participant.seatIndex === 0,
    )
    expect(hostSeat?.humanActionCount).toBeGreaterThan(0)
    expect(hostSeat?.botActionCount).toBeGreaterThan(0)
    expect(hostSeat?.humanEvidence).toBe('partial')
    expect(
      hostSeat?.segments.some((segment) => segment.controllerKind === 'human'),
    ).toBe(true)
    expect(
      hostSeat?.segments.some((segment) => segment.controllerKind === 'bot'),
    ).toBe(true)
    expect(
      result?.participants.every(
        (participant) => !('originalUserId' in participant),
      ),
    ).toBe(true)
  })
})
