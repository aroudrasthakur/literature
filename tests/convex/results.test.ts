import { describe, expect, test } from 'vitest'
import { api } from '../../convex/_generated/api'
import {
  createBackendTest,
  expectAppError,
  expireGraceNow,
  expireHumanLeases,
  finishMatchWithBots,
  runBotsUntilSeatBotAction,
  signInTestUser,
  startFilledMatch,
  startMatchUntilHostTurn,
  submitFirstLegalAction,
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

    for (let attempt = 0; attempt < 12; attempt += 1) {
      const match = await startMatchUntilHostTurn(t, host)
      await submitFirstLegalAction(
        t,
        host,
        match.gameId,
        `host-request-${attempt}`,
      )
      await expireHumanLeases(t, match.gameId)
      await expireGraceNow(t, match.gameId)
      try {
        await runBotsUntilSeatBotAction(t, match.gameId, 'A1')
      } catch {
        continue
      }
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
        hostSeat?.segments.some(
          (segment) => segment.controllerKind === 'human',
        ),
      ).toBe(true)
      expect(
        hostSeat?.segments.some((segment) => segment.controllerKind === 'bot'),
      ).toBe(true)
      expect(
        result?.participants.every(
          (participant) => !('originalUserId' in participant),
        ),
      ).toBe(true)
      return
    }

    throw new Error('The substitute bot never acted before the match ended.')
  })
})
