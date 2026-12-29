import type { ReactNode } from 'react'
import { CardSlot, PlayingCard } from './PlayingCard'

/** One calm message in the middle of the screen, with an optional way forward. */
export function NoticePage({
  title,
  children,
  action,
}: {
  title: string
  children?: ReactNode
  action?: ReactNode
}): ReactNode {
  return (
    <main className="page page-center">
      <section className="panel notice">
        <h1>{title}</h1>
        {children}
        {action}
      </section>
    </main>
  )
}

export function LoadingPage({ label }: { label: string }): ReactNode {
  return (
    <main className="page page-center">
      <p className="loading" role="status">
        {label}
      </p>
    </main>
  )
}

/** Name and one-line pitch beside the task at hand; used before a game starts. */
export function WelcomePage({
  pitch,
  aside,
  children,
}: {
  pitch: string
  aside?: ReactNode
  children: ReactNode
}): ReactNode {
  return (
    <main className="page welcome">
      <header className="welcome-intro">
        <h1 className="wordmark">Literature</h1>
        <div className="welcome-cards" aria-hidden>
          <PlayingCard cardId="H:2" />
          <PlayingCard cardId="H:3" />
          <CardSlot cardId="H:4" />
          <PlayingCard cardId="H:5" />
          <CardSlot cardId="H:6" />
          <PlayingCard cardId="H:7" />
        </div>
        <p className="lede">{pitch}</p>
        {aside}
      </header>
      <section className="panel welcome-panel">{children}</section>
    </main>
  )
}
