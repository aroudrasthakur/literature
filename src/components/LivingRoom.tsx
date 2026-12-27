import type { ReactNode } from 'react'

export function LivingRoom({ children }: { children: ReactNode }): ReactNode {
  return (
    <div className="apartment">
      <div className="apartment-wall" aria-hidden>
        <div className="wall-art wall-art-left" />
        <div className="wall-art wall-art-right" />
        <div className="bookshelf">
          <span />
          <span />
          <span />
          <span />
        </div>
        <div className="plant plant-left" />
        <div className="plant plant-right" />
        <div className="lamp lamp-left" />
        <div className="lamp lamp-right" />
      </div>
      <div className="apartment-floor" aria-hidden>
        <div className="rug" />
        <div className="sofa sofa-left" />
        <div className="sofa sofa-right" />
      </div>
      <div className="apartment-stage">{children}</div>
    </div>
  )
}
