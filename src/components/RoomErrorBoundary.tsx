import { Component, type ErrorInfo, type ReactNode } from 'react'

export class RoomErrorBoundary extends Component<
  { onReset: () => void; children: ReactNode },
  { failed: boolean }
> {
  state = { failed: false }

  static getDerivedStateFromError(): { failed: boolean } {
    return { failed: true }
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('Room view failed:', error, info.componentStack)
  }

  render(): ReactNode {
    if (this.state.failed) {
      return (
        <main className="home-screen">
          <section className="paper-card">
            <h1>That room is no longer available</h1>
            <p>The table may have closed, or you are no longer seated there.</p>
            <button
              type="button"
              className="primary-button"
              onClick={() => {
                this.setState({ failed: false })
                this.props.onReset()
              }}
            >
              Back to the apartment
            </button>
          </section>
        </main>
      )
    }
    return this.props.children
  }
}
