import {
  useCompleteChangeEmail,
  useCompletePasswordRecovery,
  useCompleteSignUpWithEmailPassword,
} from '@convex-dev/auth/methods/email-password/react'
import { type FormEvent, type ReactNode, useState } from 'react'
import { api } from '../../convex/_generated/api'
import { passwordErrorMessage } from './emailMessages'

function emailCodeFromLocation(): string | null {
  return new URLSearchParams(window.location.search).get('code')
}

export function ValidateEmailPage(): ReactNode {
  const emailCode = emailCodeFromLocation()
  if (emailCode === null) {
    return (
      <main className="auth-screen">
        <p>This link is incomplete. Use the link from your email.</p>
      </main>
    )
  }
  return <ValidateEmailWithCode emailCode={emailCode} />
}

function ValidateEmailWithCode({
  emailCode,
}: {
  emailCode: string
}): ReactNode {
  const state = useCompleteSignUpWithEmailPassword(api.auth, { emailCode })

  if (state.status === 'loading') {
    return (
      <main className="auth-screen">
        <p>Validating your email…</p>
      </main>
    )
  }
  if (state.status === 'complete') {
    return (
      <main className="auth-screen">
        <h1>Email validated</h1>
        <p>Your email address is validated and you are signed in.</p>
        <a href="/">Continue</a>
      </main>
    )
  }

  let message = 'Something went wrong. Reload the page to try again.'
  switch (state.userError.error) {
    case 'MISSING_SECRET':
      message =
        'Open this link in the browser you signed up from, or sign up again in this browser.'
      break
    case 'INVALID_CHALLENGE':
      message =
        'This link is no longer valid. It may have expired or already been used.'
      break
    case 'INCORRECT_CODE':
      message =
        'This is not the latest link. Open the newest email we sent you.'
      break
    case 'EMAIL_TAKEN':
      message = 'This email address is already in use. Sign in instead.'
      break
    case 'OTHER_ERROR':
      console.error('Validation failed:', state.userError.cause)
      break
    default:
      state.userError satisfies never
  }

  return (
    <main className="auth-screen">
      <h1>Could not validate your email</h1>
      <p role="alert">{message}</p>
      <a href="/">Back to sign in</a>
    </main>
  )
}

export function ConfirmEmailChangePage(): ReactNode {
  const emailCode = emailCodeFromLocation()
  if (emailCode === null) {
    return (
      <main className="auth-screen">
        <p>This link is incomplete. Use the link from your email.</p>
      </main>
    )
  }
  return <ConfirmEmailChangeWithCode emailCode={emailCode} />
}

function ConfirmEmailChangeWithCode({
  emailCode,
}: {
  emailCode: string
}): ReactNode {
  const state = useCompleteChangeEmail(api.auth, { emailCode })

  if (state.status === 'loading') {
    return (
      <main className="auth-screen">
        <p>Confirming your new email…</p>
      </main>
    )
  }
  if (state.status === 'complete') {
    return (
      <main className="auth-screen">
        <h1>Email address changed</h1>
        <p>The new address is now the primary address of your account.</p>
        <a href="/">Continue</a>
      </main>
    )
  }

  let message = 'Something went wrong. Reload the page to try again.'
  switch (state.userError.error) {
    case 'MISSING_SECRET':
      message =
        'Open this link in the browser you started from, then try again.'
      break
    case 'INVALID_CHALLENGE':
      message =
        'This link is no longer valid. It may have expired or already been used.'
      break
    case 'INCORRECT_CODE':
      message =
        'This is not the latest link. Open the newest email we sent you.'
      break
    case 'NOT_LOGGED_IN':
      message = 'Sign in first, then open the link again.'
      break
    case 'EMAIL_TAKEN':
      message = 'Another account validated this email address first.'
      break
    case 'WRONG_USER':
      message =
        'This link is for another account. Sign in with the account that started the change.'
      break
    case 'OTHER_ERROR':
      console.error('Email change failed:', state.userError.cause)
      break
    default:
      state.userError satisfies never
  }

  return (
    <main className="auth-screen">
      <h1>Could not change your email</h1>
      <p role="alert">{message}</p>
      <a href="/">Back to Literature</a>
    </main>
  )
}

export function ResetPasswordPage(): ReactNode {
  const emailCode = emailCodeFromLocation()
  if (emailCode === null) {
    return (
      <main className="auth-screen">
        <p>This link is incomplete. Use the link from your email.</p>
      </main>
    )
  }
  return <ResetPasswordWithCode emailCode={emailCode} />
}

function ResetPasswordWithCode({
  emailCode,
}: {
  emailCode: string
}): ReactNode {
  const state = useCompletePasswordRecovery(api.auth, { emailCode })
  const [newPassword, setNewPassword] = useState('')
  const [error, setError] = useState<string | null>(null)

  if (state.status === 'loading') {
    return (
      <main className="auth-screen">
        <p>Checking the link…</p>
      </main>
    )
  }
  if (state.status === 'complete') {
    return (
      <main className="auth-screen">
        <h1>Password reset</h1>
        <p>Your password was changed and you are signed in.</p>
        <a href="/">Continue</a>
      </main>
    )
  }
  if (state.status === 'error') {
    let message = 'This reset link cannot be used.'
    switch (state.userError.error) {
      case 'MISSING_SECRET':
        message =
          'Open this link in the browser you requested the reset from, or request a new link in this browser.'
        break
      case 'INVALID_CHALLENGE':
        message =
          'This link is no longer valid. It may have expired or already been used.'
        break
      case 'INCORRECT_CODE':
        message =
          'This is not the latest link. Open the newest email we sent you.'
        break
      default:
        state.userError satisfies never
    }
    return (
      <main className="auth-screen">
        <h1>Could not reset your password</h1>
        <p role="alert">{message}</p>
        <a href="/">Back to sign in</a>
      </main>
    )
  }

  const completePasswordRecovery = state.completePasswordRecovery
  const pending = state.pending

  async function onSubmit(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault()
    setError(null)
    const result = await completePasswordRecovery({ newPassword })
    if (result.status === 'complete') {
      return
    }
    switch (result.userError.error) {
      case 'INVALID_CHALLENGE':
      case 'INCORRECT_CODE':
        return
      case 'PASSWORD_TOO_SHORT':
      case 'PASSWORD_TOO_LONG':
      case 'PASSWORD_HAS_SURROUNDING_WHITESPACE':
      case 'PASSWORD_TOO_COMMON':
        setError(passwordErrorMessage(result.userError))
        return
      case 'OTHER_ERROR':
        console.error('Password reset failed:', result.userError.cause)
        setError('Something went wrong. Please try again.')
        return
      default:
        result.userError satisfies never
        setError('Something went wrong. Please try again.')
    }
  }

  return (
    <main className="auth-screen">
      <h1>Choose a new password</h1>
      <form className="auth-form" onSubmit={(event) => void onSubmit(event)}>
        <label>
          New password
          <input
            type="password"
            autoComplete="new-password"
            required
            value={newPassword}
            onChange={(event) => setNewPassword(event.target.value)}
            disabled={pending}
          />
        </label>
        {error !== null && <p role="alert">{error}</p>}
        <button type="submit" disabled={pending}>
          {pending ? 'Resetting…' : 'Reset password and sign in'}
        </button>
      </form>
    </main>
  )
}
