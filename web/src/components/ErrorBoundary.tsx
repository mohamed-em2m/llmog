import { Component, type ErrorInfo, type ReactNode } from "react";
import { AlertTriangle, RotateCcw } from "lucide-react";

interface ErrorBoundaryProps {
  children: ReactNode;
  resetKey?: string;
}

interface ErrorBoundaryState {
  error: Error | null;
}

export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("Route render error:", error, info.componentStack);
  }

  componentDidUpdate(prevProps: ErrorBoundaryProps) {
    if (this.state.error && prevProps.resetKey !== this.props.resetKey) {
      this.setState({ error: null });
    }
  }

  render() {
    if (this.state.error) {
      return (
        <div
          role="alert"
          className="panel animate-fade-in mx-auto my-10 flex max-w-xl flex-col items-center gap-4 p-8 text-center"
        >
          <div
            className="flex h-12 w-12 items-center justify-center rounded-2xl"
            style={{
              background: "color-mix(in srgb, var(--danger) 14%, transparent)",
              color: "var(--danger-fg)",
            }}
          >
            <AlertTriangle size={22} />
          </div>
          <div className="space-y-1">
            <h2 className="text-base font-bold" style={{ color: "var(--text)" }}>
              Something went wrong on this page
            </h2>
            <p className="break-words text-sm" style={{ color: "var(--muted)" }}>
              {this.state.error.message || "An unexpected error occurred while rendering."}
            </p>
          </div>
          <button
            type="button"
            className="btn-primary"
            onClick={() => this.setState({ error: null })}
          >
            <RotateCcw size={15} />
            Try again
          </button>
        </div>
      );
    }

    return this.props.children;
  }
}
