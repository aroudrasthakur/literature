type PasswordUserError =
  | { error: 'PASSWORD_TOO_SHORT'; minimumLength: number }
  | { error: 'PASSWORD_TOO_LONG'; maximumLength: number }
  | { error: 'PASSWORD_HAS_SURROUNDING_WHITESPACE' }
  | { error: 'PASSWORD_TOO_COMMON' }

export function retryMessage(retryAfterMs: number): string {
  return `Too many attempts. Try again in ${Math.ceil(retryAfterMs / 1000)} seconds.`
}

export function passwordErrorMessage(error: PasswordUserError): string {
  switch (error.error) {
    case 'PASSWORD_TOO_SHORT':
      return `Password must be at least ${error.minimumLength} characters.`
    case 'PASSWORD_TOO_LONG':
      return `Password must be at most ${error.maximumLength} characters.`
    case 'PASSWORD_HAS_SURROUNDING_WHITESPACE':
      return "Password can't start or end with whitespace."
    case 'PASSWORD_TOO_COMMON':
      return 'This password is too common. Please choose a different one.'
  }
}
