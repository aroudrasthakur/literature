import { useStartChangeEmail } from '@convex-dev/auth/methods/email-password/react'
import { useMutation } from 'convex/react'
import { type FormEvent, type ReactNode, useState } from 'react'
import { api } from '../../convex/_generated/api'
import { passwordErrorMessage, retryMessage } from './emailMessages'

export function AccountSettings(): ReactNode {
  return (
    <section className="account-settings">
      <ChangePasswordForm />
      <ChangeEmailForm />
    </section>
  )
}

function ChangePasswordForm(): ReactNode {
  const changePassword = useMutation(api.auth.changePassword)
  const [currentPassword, setCurrentPassword] = useState('')
  const [newPassword, setNewPassword] = useState('')
  const [signOutOtherSessions, setSignOutOtherSessions] = useState(false)
  const [pending, setPending] = useState(false)
  const [message, setMessage] = useState<string | null>(null)

  async function onSubmit(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault()
    setMessage(null)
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
        setMessage('Your password was changed.')
        return
      }
      switch (result.userError.error) {
        case 'NOT_LOGGED_IN':
          setMessage('You are not signed in.')
          return
        case 'INVALID_CREDENTIALS':
          setMessage('The current password is incorrect.')
          return
        case 'RATE_LIMITED':
          setMessage(retryMessage(result.userError.retryAfterMs))
          return
        case 'PASSWORD_TOO_SHORT':
        case 'PASSWORD_TOO_LONG':
        case 'PASSWORD_HAS_SURROUNDING_WHITESPACE':
        case 'PASSWORD_TOO_COMMON':
          setMessage(passwordErrorMessage(result.userError))
          return
        default:
          result.userError satisfies never
          setMessage('Something went wrong. Please try again.')
      }
    } catch (error) {
      console.error('Change password failed:', error)
      setMessage(
        error instanceof Error && error.message.includes('No password stored')
          ? 'This account does not use a password.'
          : 'Something went wrong. Please try again.',
      )
    } finally {
      setPending(false)
    }
  }

  return (
    <form className="auth-form" onSubmit={(event) => void onSubmit(event)}>
      <h2>Change password</h2>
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
      <label className="auth-checkbox">
        <input
          type="checkbox"
          checked={signOutOtherSessions}
          onChange={(event) => setSignOutOtherSessions(event.target.checked)}
          disabled={pending}
        />
        Sign out of all other devices
      </label>
      {message !== null && <p role="alert">{message}</p>}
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
  const [message, setMessage] = useState<string | null>(null)

  async function onSubmit(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault()
    setMessage(null)
    const result = await startChangeEmail({
      newEmail,
      currentPassword,
    })
    if (result.success) {
      setMessage(
        `We sent a link to ${newEmail}. Open it in this browser to confirm the change.`,
      )
      return
    }
    switch (result.userError.error) {
      case 'NOT_LOGGED_IN':
        setMessage('You are not signed in.')
        return
      case 'INVALID_CREDENTIALS':
        setMessage('The current password is incorrect.')
        return
      case 'INVALID_EMAIL':
        setMessage("That email address doesn't look valid.")
        return
      case 'EMAIL_TAKEN':
        setMessage('An account already exists with that email address.')
        return
      case 'RATE_LIMITED':
        setMessage(retryMessage(result.userError.retryAfterMs))
        return
      case 'PASSWORD_TOO_SHORT':
      case 'PASSWORD_TOO_LONG':
      case 'PASSWORD_HAS_SURROUNDING_WHITESPACE':
        setMessage(passwordErrorMessage(result.userError))
        return
      case 'OTHER_ERROR':
        console.error('Change email failed:', result.userError.cause)
        setMessage('Something went wrong. Please try again.')
        return
      default:
        result.userError satisfies never
        setMessage('Something went wrong. Please try again.')
    }
  }

  return (
    <form className="auth-form" onSubmit={(event) => void onSubmit(event)}>
      <h2>Change email</h2>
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
      {message !== null && <p role="alert">{message}</p>}
      <button type="submit" disabled={pending}>
        {pending ? 'Sending…' : 'Send confirmation link'}
      </button>
    </form>
  )
}
