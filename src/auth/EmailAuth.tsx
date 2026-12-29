import {
  useSignInWithEmailPassword,
  useSignUpWithEmailPassword,
  useStartPasswordRecovery,
} from '@convex-dev/auth/methods/email-password/react'
import { type FormEvent, type ReactNode, useState } from 'react'
import { api } from '../../convex/_generated/api'
import { passwordErrorMessage, retryMessage } from './emailMessages'

type AuthMode = 'sign-in' | 'sign-up' | 'reset'

export function EmailAuth(): ReactNode {
  const [mode, setMode] = useState<AuthMode>('sign-in')

  return (
    <div className="email-auth">
      {mode === 'sign-in' && <SignInForm />}
      {mode === 'sign-up' && <SignUpForm />}
      {mode === 'reset' && <ResetRequestForm />}
      <div className="button-row">
        {mode !== 'sign-in' && (
          <button
            type="button"
            className="button-quiet"
            onClick={() => setMode('sign-in')}
          >
            Sign in instead
          </button>
        )}
        {mode !== 'sign-up' && (
          <button
            type="button"
            className="button-quiet"
            onClick={() => setMode('sign-up')}
          >
            Create an account
          </button>
        )}
        {mode !== 'reset' && (
          <button
            type="button"
            className="button-quiet"
            onClick={() => setMode('reset')}
          >
            Forgot password?
          </button>
        )}
      </div>
    </div>
  )
}

function SignInForm(): ReactNode {
  const { signIn, pending } = useSignInWithEmailPassword(api.auth)
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState<string | null>(null)

  async function onSubmit(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault()
    setError(null)
    const result = await signIn({ email, password })
    if (result.status === 'complete') {
      return
    }
    switch (result.userError.error) {
      case 'USER_NOT_FOUND':
        setError(
          'No account uses that email address yet. If you just signed up, open the link we emailed you first.',
        )
        return
      case 'INVALID_CREDENTIALS':
        setError('Incorrect email or password.')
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
        console.error('Email sign-in failed:', result.userError.cause)
        setError('Something went wrong. Please try again.')
        return
      default:
        result.userError satisfies never
        setError('Something went wrong. Please try again.')
    }
  }

  return (
    <form className="form" onSubmit={(event) => void onSubmit(event)}>
      <h2>Sign in with email</h2>
      <label>
        Email
        <input
          type="email"
          autoComplete="username"
          required
          value={email}
          onChange={(event) => setEmail(event.target.value)}
          disabled={pending}
        />
      </label>
      <label>
        Password
        <input
          type="password"
          autoComplete="current-password"
          required
          value={password}
          onChange={(event) => setPassword(event.target.value)}
          disabled={pending}
        />
      </label>
      {error !== null && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      <button type="submit" disabled={pending}>
        {pending ? 'Signing in…' : 'Sign in'}
      </button>
    </form>
  )
}

function SignUpForm(): ReactNode {
  const { signUp, pending } = useSignUpWithEmailPassword(api.auth)
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [sentTo, setSentTo] = useState<string | null>(null)

  async function onSubmit(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault()
    setError(null)
    const result = await signUp({ email, password })
    if (result.success) {
      setSentTo(email)
      return
    }
    switch (result.userError.error) {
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
      case 'PASSWORD_TOO_COMMON':
        setError(passwordErrorMessage(result.userError))
        return
      case 'OTHER_ERROR':
        console.error('Email sign-up failed:', result.userError.cause)
        setError('Something went wrong. Please try again.')
        return
      default:
        result.userError satisfies never
        setError('Something went wrong. Please try again.')
    }
  }

  if (sentTo !== null) {
    return (
      <div className="form" role="status">
        <h2>Check your email</h2>
        <p>
          We sent a link to <strong>{sentTo}</strong>. Open it in this browser
          to finish creating your account.
        </p>
      </div>
    )
  }

  return (
    <form className="form" onSubmit={(event) => void onSubmit(event)}>
      <h2>Create an account</h2>
      <label>
        Email
        <input
          type="email"
          autoComplete="username"
          required
          value={email}
          onChange={(event) => setEmail(event.target.value)}
          disabled={pending}
        />
      </label>
      <label>
        Password
        <input
          type="password"
          autoComplete="new-password"
          required
          value={password}
          onChange={(event) => setPassword(event.target.value)}
          disabled={pending}
        />
      </label>
      {error !== null && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      <button type="submit" disabled={pending}>
        {pending ? 'Creating account…' : 'Create account'}
      </button>
    </form>
  )
}

function ResetRequestForm(): ReactNode {
  const { startPasswordRecovery, pending } = useStartPasswordRecovery(api.auth)
  const [email, setEmail] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [sentTo, setSentTo] = useState<string | null>(null)

  async function onSubmit(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault()
    setError(null)
    const result = await startPasswordRecovery({ email })
    if (result.success) {
      setSentTo(result.sentTo)
      return
    }
    switch (result.userError.error) {
      case 'INVALID_EMAIL':
        setError("That email address doesn't look valid.")
        return
      case 'EMAIL_NOT_FOUND':
        setError('No account exists with that email address.')
        return
      case 'RATE_LIMITED':
        setError(retryMessage(result.userError.retryAfterMs))
        return
      case 'OTHER_ERROR':
        console.error('Password reset request failed:', result.userError.cause)
        setError('Something went wrong. Please try again.')
        return
      default:
        result.userError satisfies never
        setError('Something went wrong. Please try again.')
    }
  }

  if (sentTo !== null) {
    return (
      <div className="form" role="status">
        <h2>Check your email</h2>
        <p>
          We sent a password-reset link to <strong>{sentTo}</strong>. Open it in
          this browser. The link stops working after 10 minutes.
        </p>
      </div>
    )
  }

  return (
    <form className="form" onSubmit={(event) => void onSubmit(event)}>
      <h2>Reset your password</h2>
      <label>
        Email
        <input
          type="email"
          autoComplete="username"
          required
          value={email}
          onChange={(event) => setEmail(event.target.value)}
          disabled={pending}
        />
      </label>
      {error !== null && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      <button type="submit" disabled={pending}>
        {pending ? 'Sending…' : 'Send reset link'}
      </button>
    </form>
  )
}
