import { useEffect, useState } from "react";
import { Activity, Globe, ServerOff, Server as ServerIcon } from "lucide-react";
import { getServerStatus } from "../lib/api";
import { useApp } from "../state/AppContext";
import type { ServerStatus } from "../lib/types";
import { Badge } from "./ui";

export function ServerHealthBadge() {
  const { settings } = useApp();
  const [status, setStatus] = useState<ServerStatus | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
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
  }, []);

  if (settings?.endpoint_mode === "decisions") {
    return (
      <span title="OpenRouter Decisions API">
        <Badge tone="ok">
          Decisions · {settings.decisions?.model || "decision model"}
        </Badge>
      </span>
    );
  }
  if (settings?.endpoint_mode === "external") {
    return (
      <Badge tone="info">
        <Globe size={12} /> External API
      </Badge>
    );
  }
  if (failed) {
    return (
      <Badge tone="danger">
        <ServerOff size={12} /> Backend offline
      </Badge>
    );
  }
  if (!status) {
    return (
      <Badge tone="neutral">
        <Activity size={12} /> Checking…
      </Badge>
    );
  }
  if (status.healthy) {
    return (
      <Badge tone="ok">
        <ServerIcon size={12} /> Server :&nbsp;{status.port}
      </Badge>
    );
  }
  if (status.running) {
    return (
      <Badge tone="warn">
        <Activity size={12} /> Warming up
      </Badge>
    );
  }
  return (
    <Badge tone="neutral">
      <ServerOff size={12} /> Server stopped
    </Badge>
  );
}
