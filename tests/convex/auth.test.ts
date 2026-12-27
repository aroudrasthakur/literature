import { describe, expect, test } from 'vitest'
import { api } from '../../convex/_generated/api'
import { createBackendTest, signInTestUser } from './helpers'

describe('auth', () => {
  test('rejects anonymous profile reads', async () => {
    const t = createBackendTest()
    await expect(t.query(api.users.me, {})).rejects.toThrowError(
      'Sign in is required.',
    )
  })

  test('rejects anonymous profile updates', async () => {
    const t = createBackendTest()
    await expect(
      t.mutation(api.users.updateProfile, { displayName: 'Nope' }),
    ).rejects.toThrowError('Sign in is required.')
  })

  test('returns only the signed-in profile', async () => {
    const t = createBackendTest()
    const alice = await signInTestUser(t, 'Alice')
    const bob = await signInTestUser(t, 'Bob')

    await expect(alice.asUser.query(api.users.me, {})).resolves.toMatchObject({
      id: alice.userId,
      displayName: 'Alice',
      signInMethod: 'emailPassword',
    })
    await expect(bob.asUser.query(api.users.me, {})).resolves.toMatchObject({
      id: bob.userId,
      displayName: 'Bob',
      signInMethod: 'emailPassword',
    })
  })

  test('reports whether Resend is configured for email delivery', async () => {
    const t = createBackendTest()
    await expect(t.query(api.auth.emailDeliveryConfigured, {})).resolves.toBe(
      true,
    )
  })
})
