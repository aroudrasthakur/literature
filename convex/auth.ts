import { setupConvexAuth } from '@convex-dev/auth/server'
import { setupEmailPassword } from '@convex-dev/auth/methods/email-password/server'
import { setupGoogle } from '@convex-dev/auth/methods/google/server'
import { v } from 'convex/values'
import { components, internal } from './_generated/api'
import { env, query } from './_generated/server'

const SITE_URL = env.SITE_URL ?? 'http://localhost:5173'
const SENDER_EMAIL = env.SENDER_EMAIL ?? 'onboarding@resend.dev'
const SENDER_NAME = env.SENDER_NAME ?? 'Literature'

const auth = setupConvexAuth({ component: components.auth })

export const { signOut, refreshSession, isAuthenticated } = auth

export const emailDeliveryConfigured = query({
  args: {},
  returns: v.boolean(),
  handler: async () => {
    const apiKey = env.RESEND_API_KEY
    return apiKey !== undefined && apiKey.length > 0
  },
})

export const { startSignInWithGoogle, completeSignInWithGoogle } = setupGoogle(
  auth,
  {
    component: components.authGoogle,
    allowedRedirectOrigins: [SITE_URL],
  },
).attachUserCallbacks({
  createUser: internal.users.createUser,
})

export const {
  signUpWithEmailPassword,
  completeSignUpWithEmailPassword,
  signInWithEmailPassword,
  changePassword,
  startChangeEmail,
  completeChangeEmail,
  startPasswordRecovery,
  checkPasswordRecovery,
  completePasswordRecovery,
} = setupEmailPassword(auth, {
  component: components.authEmail,
  passwordComponent: components.authPassword,
  emailSender: {
    kind: 'resend',
    sendEmail: components.resend.lib.sendEmail,
    apiKey: env.RESEND_API_KEY ?? '',
    from: `${SENDER_NAME} <${SENDER_EMAIL}>`,
  },
  urls: {
    signUp: `${SITE_URL}/validate-email`,
    changeEmail: `${SITE_URL}/confirm-email-change`,
    recovery: `${SITE_URL}/reset-password`,
  },
}).attachUserCallbacks({
  createUser: internal.users.createUser,
})
