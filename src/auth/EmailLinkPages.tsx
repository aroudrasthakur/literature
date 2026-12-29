import {
  useCompleteChangeEmail,
  useCompletePasswordRecovery,
  useCompleteSignUpWithEmailPassword,
} from '@convex-dev/auth/methods/email-password/react'
import { type FormEvent, type ReactNode, useState } from 'react'
import { api } from '../../convex/_generated/api'
import { LoadingPage, NoticePage } from '../components/Page'
import { passwordErrorMessage } from './emailMessages'

function emailCodeFromLocation(): string | null {
  return new URLSearchParams(window.location.search).get('code')
}

function HomeLink({
  label = 'Back to Literature',
}: {
  label?: string
}): ReactNode {
  return (
    <a className="button button-primary" href="/">
      {label}
    </a>
  )
}

export function ValidateEmailPage(): ReactNode {
  const emailCode = emailCodeFromLocation()
  if (emailCode === null) {
    return (
      <NoticePage title="This link is incomplete" action={<HomeLink />}>
        <p>Open the full link from your email.</p>
      </NoticePage>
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
    return <LoadingPage label="Validating your email…" />
  }
  if (state.status === 'complete') {
    return (
      <NoticePage
        title="Email validated"
        action={<HomeLink label="Continue" />}
      >
        <p>Your email address is validated and you are signed in.</p>
      </NoticePage>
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
    <NoticePage
      title="Could not validate your email"
      action={<HomeLink label="Back to sign in" />}
    >
      <p role="alert">{message}</p>
    </NoticePage>
  )
}

export function ConfirmEmailChangePage(): ReactNode {
  const emailCode = emailCodeFromLocation()
  if (emailCode === null) {
    return (
      <NoticePage title="This link is incomplete" action={<HomeLink />}>
        <p>Open the full link from your email.</p>
      </NoticePage>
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
    return <LoadingPage label="Confirming your new email…" />
  }
  if (state.status === 'complete') {
    return (
      <NoticePage
        title="Email address changed"
        action={<HomeLink label="Continue" />}
      >
        <p>The new address is now the primary address of your account.</p>
      </NoticePage>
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
    <NoticePage
      title="Could not change your email"
      action={<HomeLink label="Back to Literature" />}
    >
      <p role="alert">{message}</p>
    </NoticePage>
  )
}

export function ResetPasswordPage(): ReactNode {
  const emailCode = emailCodeFromLocation()
  if (emailCode === null) {
    return (
      <NoticePage title="This link is incomplete" action={<HomeLink />}>
        <p>Open the full link from your email.</p>
      </NoticePage>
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
    return <LoadingPage label="Checking the link…" />
  }
  if (state.status === 'complete') {
    return (
      <NoticePage title="Password reset" action={<HomeLink label="Continue" />}>
        <p>Your password was changed and you are signed in.</p>
      </NoticePage>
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
      <NoticePage
        title="Could not reset your password"
        action={<HomeLink label="Back to sign in" />}
      >
        <p role="alert">{message}</p>
      </NoticePage>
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
    <NoticePage title="Choose a new password">
      <form className="form" onSubmit={(event) => void onSubmit(event)}>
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
        {error !== null && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
        <button type="submit" className="button-primary" disabled={pending}>
          {pending ? 'Resetting…' : 'Reset password and sign in'}
        </button>
      </form>
    </NoticePage>
  )
}
