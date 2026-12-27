import { describe, expect, test } from 'vitest'
import { api } from '../../convex/_generated/api'
import {
  connectSeat,
  createBackendTest,
  expectAppError,
  signInTestUser,
  startFilledMatch,
  startMatchUntilHostTurn,
  submitFirstLegalAction,
} from './helpers'

describe('games', () => {
  test('returns only the viewer hand and public card counts', async () => {
    const t = createBackendTest()
    const host = await signInTestUser(t, 'Host')
    const stranger = await signInTestUser(t, 'Stranger')
    const match = await startFilledMatch({ host })

    const view = await host.asUser.query(api.games.getView, {
      gameId: match.gameId,
    })
    expect(view.observation.ownHand.length).toBeGreaterThan(0)
    expect(view.observation.public.finalHands).toBeNull()
    for (const player of view.observation.public.players) {
      expect(player).toHaveProperty('cardCount')
      expect(player).not.toHaveProperty('cards')
    }

    await expectAppError(
      stranger.asUser.query(api.games.getView, { gameId: match.gameId }),
      'FORBIDDEN',
    )
  })

  test('accepts a legal request once and rejects a reused action ID with a different payload', async () => {
    const t = createBackendTest()
    const host = await signInTestUser(t, 'Host')
    const match = await startMatchUntilHostTurn(t, host)
    const sessionEpoch = await connectSeat(host, match.gameId)
    const view = await host.asUser.query(api.games.getView, {
      gameId: match.gameId,
    })
    if (view.observation.legalActions.kind !== 'question') {
      throw new Error('Expected the host to have a question turn.')
    }
    const first = view.observation.legalActions.requests[0]
    const second = view.observation.legalActions.requests[1]
    if (first === undefined || second === undefined) {
      throw new Error('Expected at least two legal requests.')
    }

    const payload = {
      gameId: match.gameId,
      actionId: 'host-request-1',
      expectedPhaseId: view.observation.public.phaseId,
      expectedRevision: view.observation.public.revision,
      controllerEpoch: view.controllerEpoch,
      sessionEpoch,
      action: {
        type: 'REQUEST_CARD' as const,
        cardId: first.cardId,
        targetId: first.targetId,
      },
    }

    await expect(
      host.asUser.mutation(api.games.submitAction, payload),
    ).resolves.toEqual({ status: 'accepted' })
    await expect(
      host.asUser.mutation(api.games.submitAction, payload),
    ).resolves.toEqual({ status: 'accepted' })

    await expectAppError(
      host.asUser.mutation(api.games.submitAction, {
        ...payload,
        action: {
          type: 'REQUEST_CARD',
          cardId: second.cardId,
          targetId: second.targetId,
        },
      }),
      'ACTION_ID_CONFLICT',
    )
  })

  test('rejects a stale revision', async () => {
    const t = createBackendTest()
    const host = await signInTestUser(t, 'Host')
    const match = await startMatchUntilHostTurn(t, host)
    await submitFirstLegalAction(t, host, match.gameId, 'host-request-1')

    const sessionEpoch = await connectSeat(host, match.gameId)
    const view = await host.asUser.query(api.games.getView, {
      gameId: match.gameId,
    })
    await expectAppError(
      host.asUser.mutation(api.games.submitAction, {
        gameId: match.gameId,
        actionId: 'host-stale',
        expectedPhaseId: view.observation.public.phaseId,
        expectedRevision: 0,
        controllerEpoch: view.controllerEpoch,
        sessionEpoch,
        action: { type: 'START_DECLARATION' },
      }),
      'STALE_REVISION',
    )
  })
})
