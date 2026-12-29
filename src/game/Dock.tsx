import type { ReactNode, Ref } from 'react'

/** The bar under the hand that always answers "what can I do now?". */
export function Dock({
  title,
  detail,
  isLit = false,
  error,
  timer,
  children,
  ref,
}: {
  title: string
  detail?: string
  isLit?: boolean
  error: string | null
  timer?: ReactNode
  children?: ReactNode
  ref?: Ref<HTMLElement>
}): ReactNode {
  return (
    <section
      ref={ref}
      className={`dock${isLit ? ' is-lit' : error === null ? ' is-idle' : ''}`}
      aria-label="Your move"
      tabIndex={-1}
    >
      <div className="dock-text">
        <h2>{title}</h2>
        {detail !== undefined && <p>{detail}</p>}
      </div>
      {timer}
      {children !== undefined && <div className="dock-actions">{children}</div>}
      {error !== null && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
    </section>
  )
}
