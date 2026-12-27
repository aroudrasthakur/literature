import { describe, expect, test } from 'vitest'
import { api } from '../../convex/_generated/api'
import { createBackendTest } from './helpers'

describe('email password', () => {
  test('rejects an invalid sign-up address before creating a session', async () => {
    const t = createBackendTest()
    const fromBrowser = t.withRequestMetadata({ ip: '203.0.113.7' })

    await expect(
      fromBrowser.mutation(api.auth.signUpWithEmailPassword, {
        email: 'not-an-email',
        password: 'correct horse battery staple',
      }),
    ).resolves.toMatchObject({
      success: false,
      userError: { error: 'INVALID_EMAIL' },
    })
  })

  test('rejects sign-in for an unknown email address', async () => {
    const t = createBackendTest()
    const fromBrowser = t.withRequestMetadata({ ip: '203.0.113.8' })

    await expect(
      fromBrowser.mutation(api.auth.signInWithEmailPassword, {
        email: 'missing@example.com',
        password: 'correct horse battery staple',
      }),
    ).resolves.toMatchObject({
      status: 'error',
      userError: { error: 'USER_NOT_FOUND' },
    })
  })

  test('rejects a password change when nobody is signed in', async () => {
    const t = createBackendTest()
    await expect(
      t.mutation(api.auth.changePassword, {
        currentPassword: 'correct horse battery staple',
        newPassword: 'another correct horse battery',
      }),
    ).resolves.toMatchObject({
      success: false,
      userError: { error: 'NOT_LOGGED_IN' },
    })
  })
})
