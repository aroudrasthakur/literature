import { describe, expect, test } from 'vitest'
import { api } from '../../convex/_generated/api'
import { createBackendTest, expectAppError, signInTestUser } from './helpers'

describe('rooms', () => {
  test('rejects anonymous room creation', async () => {
    const t = createBackendTest()
    await expectAppError(t.mutation(api.rooms.create, {}), 'UNAUTHENTICATED')
  })

  test('lets a second player join and hides the room from nonmembers', async () => {
    const t = createBackendTest()
    const host = await signInTestUser(t, 'Host')
    const guest = await signInTestUser(t, 'Guest')
    const stranger = await signInTestUser(t, 'Stranger')

    const created = await host.asUser.mutation(api.rooms.create, {})
    const joined = await guest.asUser.mutation(api.rooms.joinByCode, {
      code: created.code,
    })
    expect(joined.roomId).toBe(created.roomId)

    const duplicate = await guest.asUser.mutation(api.rooms.joinByCode, {
      code: created.code,
    })
    expect(duplicate.roomId).toBe(created.roomId)

    const view = await guest.asUser.query(api.rooms.get, {
      roomId: created.roomId,
    })
    expect(view.members).toHaveLength(2)

    await expectAppError(
      stranger.asUser.query(api.rooms.get, { roomId: created.roomId }),
      'FORBIDDEN',
    )
  })

  test('rejects a seventh occupant and host-only bot changes from guests', async () => {
    const t = createBackendTest()
    const host = await signInTestUser(t, 'Host')
    const created = await host.asUser.mutation(api.rooms.create, {})

    for (let index = 0; index < 5; index += 1) {
      const guest = await signInTestUser(t, `Guest ${index + 1}`)
      await guest.asUser.mutation(api.rooms.joinByCode, { code: created.code })
    }

    const extra = await signInTestUser(t, 'Extra')
    await expectAppError(
      extra.asUser.mutation(api.rooms.joinByCode, { code: created.code }),
      'ROOM_FULL',
    )

    const guest = await signInTestUser(t, 'Outsider')
    await expectAppError(
      guest.asUser.mutation(api.rooms.addBot, {
        roomId: created.roomId,
        difficulty: 40,
      }),
      'FORBIDDEN',
    )
  })

  test('starts only after six seats are filled and every human is ready', async () => {
    const t = createBackendTest()
    const host = await signInTestUser(t, 'Host')
    const created = await host.asUser.mutation(api.rooms.create, {})

    await expectAppError(
      host.asUser.mutation(api.rooms.startGame, { roomId: created.roomId }),
      'ROOM_NOT_READY',
    )

    for (let index = 0; index < 5; index += 1) {
      await host.asUser.mutation(api.rooms.addBot, {
        roomId: created.roomId,
        difficulty: 50,
      })
    }

    await expectAppError(
      host.asUser.mutation(api.rooms.startGame, { roomId: created.roomId }),
      'ROOM_NOT_READY',
    )

    await host.asUser.mutation(api.rooms.setReady, {
      roomId: created.roomId,
      ready: true,
    })
    const started = await host.asUser.mutation(api.rooms.startGame, {
      roomId: created.roomId,
    })
    await expect(
      host.asUser.mutation(api.rooms.startGame, { roomId: created.roomId }),
    ).resolves.toEqual({ gameId: started.gameId })
    const room = await host.asUser.query(api.rooms.get, {
      roomId: created.roomId,
    })
    expect(room.activeGameId).toBe(started.gameId)
  })

  test('transfers host to the longest-present human when the host leaves', async () => {
    const t = createBackendTest()
    const host = await signInTestUser(t, 'Host')
    const guest = await signInTestUser(t, 'Guest')
    const created = await host.asUser.mutation(api.rooms.create, {})
    await guest.asUser.mutation(api.rooms.joinByCode, { code: created.code })

    await host.asUser.mutation(api.rooms.leave, { roomId: created.roomId })
    const room = await guest.asUser.query(api.rooms.get, {
      roomId: created.roomId,
    })
    expect(room.hostUserId).toBe(guest.userId)
    expect(room.members).toHaveLength(1)
  })

  test('rejects invalid bot difficulty and guest lobby controls', async () => {
    const t = createBackendTest()
    const host = await signInTestUser(t, 'Host')
    const guest = await signInTestUser(t, 'Guest')
    const created = await host.asUser.mutation(api.rooms.create, {})
    await guest.asUser.mutation(api.rooms.joinByCode, { code: created.code })

    await expectAppError(
      host.asUser.mutation(api.rooms.addBot, {
        roomId: created.roomId,
        difficulty: 140,
      }),
      'INVALID_DIFFICULTY',
    )
    await expectAppError(
      guest.asUser.mutation(api.rooms.startGame, { roomId: created.roomId }),
      'FORBIDDEN',
    )
  })

  test('rate-limits repeated room-code joins', async () => {
    const t = createBackendTest()
    const host = await signInTestUser(t, 'Host')
    const guest = await signInTestUser(t, 'Guest')
    const created = await host.asUser.mutation(api.rooms.create, {})

    for (let attempt = 0; attempt < 10; attempt += 1) {
      await guest.asUser.mutation(api.rooms.joinByCode, { code: created.code })
    }

    await expectAppError(
      guest.asUser.mutation(api.rooms.joinByCode, { code: 'ZZZZZZZZ' }),
      'RATE_LIMITED',
    )
  })
})
