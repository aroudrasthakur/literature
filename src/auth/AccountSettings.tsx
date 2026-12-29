import { useStartChangeEmail } from '@convex-dev/auth/methods/email-password/react'
import { useMutation } from 'convex/react'
import { type FormEvent, type ReactNode, useState } from 'react'
import { api } from '../../convex/_generated/api'
import { passwordErrorMessage, retryMessage } from './emailMessages'

export function AccountSettings(): ReactNode {
  return (
    <section className="account" id="account" aria-label="Account">
      <ChangePasswordForm />
      <ChangeEmailForm />
    </section>
  )
}

function FormResult({
  error,
  success,
}: {
  error: string | null
  success: string | null
}): ReactNode {
  if (error !== null) {
    return (
      <p className="error" role="alert">
        {error}
      </p>
    )
  }
  return success === null ? null : (
    <p className="success" role="status">
      {success}
    </p>
  )
}

function ChangePasswordForm(): ReactNode {
  const changePassword = useMutation(api.auth.changePassword)
  const [currentPassword, setCurrentPassword] = useState('')
  const [newPassword, setNewPassword] = useState('')
  const [signOutOtherSessions, setSignOutOtherSessions] = useState(false)
  const [pending, setPending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [success, setSuccess] = useState<string | null>(null)

  async function onSubmit(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault()
    setError(null)
    setSuccess(null)
    setPending(true)
    try {
      const result = await changePassword({
        currentPassword,
        newPassword,
        signOutOtherSessions,
      })
      if (result.success) {
        setCurrentPassword('')
        setNewPassword('')
        setSuccess('Your password was changed.')
        return
      }
      switch (result.userError.error) {
        case 'NOT_LOGGED_IN':
          setError('You are not signed in.')
          return
        case 'INVALID_CREDENTIALS':
          setError('The current password is incorrect.')
          return
        case 'RATE_LIMITED':
          setError(retryMessage(result.userError.retryAfterMs))
          return
        case 'PASSWORD_TOO_SHORT':
        case 'PASSWORD_TOO_LONG':
        case 'PASSWORD_HAS_SURROUNDING_WHITESPACE':
        case 'PASSWORD_TOO_COMMON':
          setError(passwordErrorMessage(result.userError))
          return
        default:
          result.userError satisfies never
          setError('Something went wrong. Please try again.')
      }
    } catch (error) {
      console.error('Change password failed:', error)
      setError(
        error instanceof Error && error.message.includes('No password stored')
          ? 'This account does not use a password.'
          : 'Something went wrong. Please try again.',
      )
    } finally {
      setPending(false)
    }
  }

  return (
    <form className="form" onSubmit={(event) => void onSubmit(event)}>
      <h3>Change password</h3>
      <label>
        Current password
        <input
          type="password"
          autoComplete="current-password"
          required
          value={currentPassword}
          onChange={(event) => setCurrentPassword(event.target.value)}
          disabled={pending}
        />
      </label>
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
      <label className="checkbox">
        <input
          type="checkbox"
          checked={signOutOtherSessions}
          onChange={(event) => setSignOutOtherSessions(event.target.checked)}
          disabled={pending}
        />
        Sign out of all other devices
      </label>
      <FormResult error={error} success={success} />
      <button type="submit" disabled={pending}>
        {pending ? 'Changing…' : 'Change password'}
      </button>
    </form>
  )
}

function ChangeEmailForm(): ReactNode {
  const { startChangeEmail, pending } = useStartChangeEmail(api.auth)
  const [newEmail, setNewEmail] = useState('')
  const [currentPassword, setCurrentPassword] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [success, setSuccess] = useState<string | null>(null)

  async function onSubmit(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault()
    setError(null)
    setSuccess(null)
    const result = await startChangeEmail({
      newEmail,
      currentPassword,
    })
    if (result.success) {
      setSuccess(
        `We sent a link to ${newEmail}. Open it in this browser to confirm the change.`,
      )
      return
    }
    switch (result.userError.error) {
      case 'NOT_LOGGED_IN':
        setError('You are not signed in.')
        return
      case 'INVALID_CREDENTIALS':
        setError('The current password is incorrect.')
        return
      case 'INVALID_EMAIL':
        setError("That email address doesn't look valid.")
        return
      case 'EMAIL_TAKEN':
        setError('An account already exists with that email address.')
        return
      case 'RATE_LIMITED':
        setError(retryMessage(result.userError.retryAfterMs))
        return
      case 'PASSWORD_TOO_SHORT':
      case 'PASSWORD_TOO_LONG':
      case 'PASSWORD_HAS_SURROUNDING_WHITESPACE':
        setError(passwordErrorMessage(result.userError))
        return
      case 'OTHER_ERROR':
        console.error('Change email failed:', result.userError.cause)
        setError('Something went wrong. Please try again.')
        return
      default:
        result.userError satisfies never
        setError('Something went wrong. Please try again.')
    }
  }

  return (
    <form className="form" onSubmit={(event) => void onSubmit(event)}>
      <h3>Change email</h3>
      <label>
        New email
        <input
          type="email"
          autoComplete="off"
          required
          value={newEmail}
          onChange={(event) => setNewEmail(event.target.value)}
          disabled={pending}
        />
      </label>
      <label>
        Current password
        <input
          type="password"
          autoComplete="current-password"
          required
          value={currentPassword}
          onChange={(event) => setCurrentPassword(event.target.value)}
          disabled={pending}
        />
      </label>
      <FormResult error={error} success={success} />
      <button type="submit" disabled={pending}>
        {pending ? 'Sending…' : 'Send confirmation link'}
      </button>
    </form>
  )
}
