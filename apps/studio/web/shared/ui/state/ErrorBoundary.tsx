// A part of the page that can fail alone. If a mistake in the code of the Studio stops the part
// from being drawn, a message takes its place. The rest of the page stays as it is, with its edits.
import { Component, type ReactNode } from 'react';

interface Props {
  // The content to show after a failure, from the message of the error
  failed: (message: string) => ReactNode;
  children: ReactNode;
}

interface State {
  // The message of the error; null if there is none
  message: string | null;
}

export class ErrorBoundary extends Component<Props, State> {
  override state: State = { message: null };

  static getDerivedStateFromError(error: unknown): State {
    return { message: error instanceof Error ? error.message : String(error) };
  }

  override render() {
    return this.state.message === null
      ? this.props.children
      : this.props.failed(this.state.message);
  }
}
