// A part of the page that can fail by itself: if it cannot be drawn (a
// mistake of the Studio), what is said of the failure is shown in its
// place, and the rest of the page stays as it is, with its edits.
import { Component, type ReactNode } from 'react';

interface Props {
  // What is shown in the place of the part, by the message of its error
  failed: (message: string) => ReactNode;
  children: ReactNode;
}

interface State {
  // The message of the error (null: none)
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
