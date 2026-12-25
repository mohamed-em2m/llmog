import { useEffect, useState } from "react";
import { ExternalLink, Globe } from "lucide-react";
import { getTunnel } from "../lib/api";
import { useApp } from "../state/AppContext";
import { Badge } from "./ui";

/**
 * Shows a clickable Cloudflare Tunnel badge in the header whenever
 * `start_web.sh` has published a public URL. Polls briefly so pages opened
 * before the tunnel finishes registering still pick up the URL.
 */
export function TunnelBadge() {
  const { meta } = useApp();
  const [url, setUrl] = useState(meta?.public_url || "");

  useEffect(() => {
    if (meta?.public_url) setUrl(meta.public_url);
  }, [meta?.public_url]);

  useEffect(() => {
    if (url) return;
    let alive = true;
    const poll = async () => {
      try {
        const res = await getTunnel();
        if (alive && res.url) setUrl(res.url);
      } catch {
        /* local-only or offline */
      }
    };
    void poll();
    const timer = window.setInterval(poll, 5000);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, [url]);

  if (!url) return null;

  return (
    <a
      href={url}
      target="_blank"
      rel="noreferrer"
      className="inline-flex no-underline"
      title={`Cloudflare Tunnel: ${url}`}
    >
      <Badge tone="accent">
        <Globe size={12} /> Tunnel <ExternalLink size={11} />
      </Badge>
    </a>
  );
}
