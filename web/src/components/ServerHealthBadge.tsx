import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import {
  Activity,
  CheckCircle2,
  Globe,
  Loader2,
  ServerOff,
  Server as ServerIcon,
  SlidersHorizontal,
  XCircle,
  Zap,
} from "lucide-react";
import { getServerStatus, testEndpoint } from "../lib/api";
import { useApp } from "../state/AppContext";
import type { ServerStatus } from "../lib/types";
import { Badge, Button } from "./ui";
import { cx } from "../lib/format";

export function EndpointChip() {
  const { settings } = useApp();
  const [status, setStatus] = useState<ServerStatus | null>(null);
  const [failed, setFailed] = useState(false);
  const [open, setOpen] = useState(false);
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<{ ok: boolean; message: string } | null>(null);
  const rootRef = useRef<HTMLDivElement>(null);
  const mode = settings?.endpoint_mode || "local";

  useEffect(() => {
    if (mode !== "local") return;
    let alive = true;
    const poll = async () => {
      try {
        const next = await getServerStatus();
        if (alive) {
          setStatus(next);
          setFailed(false);
        }
      } catch {
        if (alive) setFailed(true);
      }
    };
    void poll();
    const timer = window.setInterval(poll, 6000);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, [mode]);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  const runTest = async () => {
    if (!settings) return;
    setTesting(true);
    setTestResult(null);
    try {
      if (mode === "decisions") {
        const d = settings.decisions;
        const res = await testEndpoint(d.base_url, d.api_key, d.model, "decisions");
        setTestResult(res);
      } else if (mode === "external") {
        const e = settings.external;
        const res = await testEndpoint(e.url, e.api_key, e.model);
        setTestResult(res);
      } else {
        setTestResult(null);
      }
    } catch (err) {
      setTestResult({ ok: false, message: err instanceof Error ? err.message : "Test failed." });
    } finally {
      setTesting(false);
    }
  };

  let dot = <Activity size={12} />;
  let label = "Local";
  let tone: "ok" | "warn" | "danger" | "neutral" | "info" | "accent" = "neutral";

  if (mode === "decisions") {
    dot = <Globe size={12} />;
    label = `Decisions · ${settings?.decisions?.model || "no model"}`;
    tone = "accent";
  } else if (mode === "external") {
    dot = <Globe size={12} />;
    label = `External · ${settings?.external?.model || "no model"}`;
    tone = "info";
  } else if (failed) {
    dot = <ServerOff size={12} />;
    label = "Backend offline";
    tone = "danger";
  } else if (!status) {
    label = "Checking local…";
  } else if (status.healthy) {
    dot = <ServerIcon size={12} />;
    label = `Local · :${status.port}`;
    tone = "ok";
  } else if (status.running) {
    label = "Local · starting";
    tone = "warn";
  } else {
    dot = <ServerOff size={12} />;
    label = "Local · stopped";
  }

  const canTest = mode === "external" || mode === "decisions";

  return (
    <div ref={rootRef} className="relative">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        aria-haspopup="dialog"
        className="rounded-full"
        title="Inference endpoint status"
      >
        <Badge tone={tone} className="max-w-[190px] normal-case tracking-normal">
          <span className="truncate">
            {dot}
            <span className="ml-1">{label}</span>
          </span>
        </Badge>
      </button>
      {open ? (
        <div
          role="dialog"
          aria-label="Inference endpoint"
          className="panel absolute right-0 top-10 z-50 w-[min(92vw,340px)] p-4"
        >
          <div className="flex items-center justify-between gap-2">
            <div className="text-xs font-bold uppercase tracking-wide" style={{ color: "var(--muted)" }}>
              Active endpoint
            </div>
            <button
              type="button"
              onClick={() => setOpen(false)}
              className="text-xs font-semibold"
              style={{ color: "var(--muted)" }}
            >
              Close
            </button>
          </div>
          <div className="mt-2 flex flex-col gap-1.5 text-xs">
            <div className="font-semibold" style={{ color: "var(--text)" }}>
              {mode === "local"
                ? "Local server"
                : mode === "decisions"
                  ? "OpenRouter Decisions API"
                  : "External OpenAI-compatible API"}
            </div>
            {mode === "local" ? (
              <>
                <div className="break-all font-mono text-[11px]" style={{ color: "var(--text-soft)" }}>
                  {status?.url || `http://localhost:${settings?.local?.port ?? 8080}`}
                </div>
                <div style={{ color: "var(--muted)" }}>
                  {settings?.local?.model || "No model configured"}
                </div>
                <div className="mt-1 flex flex-wrap items-center gap-1.5">
                  {status?.healthy ? (
                    <Badge tone="ok">Healthy</Badge>
                  ) : status?.running ? (
                    <Badge tone="warn">Starting</Badge>
                  ) : (
                    <Badge tone="neutral">Stopped</Badge>
                  )}
                  {status?.health_latency_ms ? (
                    <span className="chip">{status.health_latency_ms.toFixed(0)} ms</span>
                  ) : null}
                </div>
              </>
            ) : (
              <>
                <div className="break-all font-mono text-[11px]" style={{ color: "var(--text-soft)" }}>
                  {mode === "decisions" ? settings?.decisions?.base_url : settings?.external?.url}
                </div>
                <div style={{ color: "var(--muted)" }}>
                  Model: <span style={{ color: "var(--text)" }}>{mode === "decisions" ? settings?.decisions?.model : settings?.external?.model}</span>
                </div>
              </>
            )}
          </div>
          <div className="mt-3 flex flex-wrap items-center gap-2">
            {canTest ? (
              <Button
                variant="ghost"
                className="!px-2.5 !py-1.5 text-xs"
                onClick={() => void runTest()}
                loading={testing}
              >
                <Zap size={13} /> Test connection
              </Button>
            ) : null}
            <Link
              to="/endpoint"
              onClick={() => setOpen(false)}
              className={cx(
                "inline-flex items-center gap-1.5 rounded-xl border px-2.5 py-1.5 text-xs font-semibold no-underline",
              )}
              style={{ borderColor: "var(--border)", color: "var(--text)" }}
            >
              <SlidersHorizontal size={13} /> Configure
            </Link>
          </div>
          {testing ? (
            <div className="mt-2 flex items-center gap-1.5 text-[11px]" style={{ color: "var(--muted)" }}>
              <Loader2 size={12} className="animate-spin" /> Testing endpoint…
            </div>
          ) : null}
          {testResult ? (
            <div
              className="mt-2 flex items-start gap-1.5 rounded-lg px-2 py-1.5 text-[11px]"
              style={{
                background: testResult.ok
                  ? "color-mix(in srgb, var(--ok) 12%, transparent)"
                  : "color-mix(in srgb, var(--danger) 12%, transparent)",
                color: testResult.ok ? "var(--ok-fg)" : "var(--danger-fg)",
              }}
            >
              {testResult.ok ? (
                <CheckCircle2 size={13} className="mt-0.5 shrink-0" />
              ) : (
                <XCircle size={13} className="mt-0.5 shrink-0" />
              )}
              <span className="break-words">{testResult.message}</span>
            </div>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}

export function ServerHealthBadge() {
  return <EndpointChip />;
}
