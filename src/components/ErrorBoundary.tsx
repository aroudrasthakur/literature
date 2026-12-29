import { Component, type ErrorInfo, type ReactNode } from 'react'
import { NoticePage } from './Page'

export class ErrorBoundary extends Component<
  {
    title: string
    message: string
    actionLabel: string
    onReset: () => void
    children: ReactNode
  },
  { failed: boolean }
> {
  state = { failed: false }

  static getDerivedStateFromError(): { failed: boolean } {
    return { failed: true }
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('View failed:', error, info.componentStack)
  }

  render(): ReactNode {
    if (!this.state.failed) {
      return this.props.children
    }
    return (
      <NoticePage
        title={this.props.title}
        action={
          <button
            type="button"
            className="button-primary"
            onClick={() => {
              this.setState({ failed: false })
              this.props.onReset()
            }}
          >
            {this.props.actionLabel}
          </button>
        }
      >
        <p>{this.props.message}</p>
      </NoticePage>
    )
  }
}
