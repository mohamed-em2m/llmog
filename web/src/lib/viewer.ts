/** Pure helpers shared by the detection viewer, batch grid and tests. */

export const VIEWER_PALETTE = [
  "#FF3B30",
  "#2196F3",
  "#34C759",
  "#FF9500",
  "#AF52DE",
  "#00C7BE",
  "#FF2D55",
  "#8BC34A",
  "#FFB300",
  "#5C6BC0",
  "#26A69A",
  "#EC407A",
];

function hashString(value: string): number {
  let hash = 5381;
  for (let i = 0; i < value.length; i += 1) {
    hash = ((hash << 5) + hash + value.charCodeAt(i)) >>> 0;
  }
  return hash;
}

/** Stable color for a class label, independent of detection order. */
export function colorForLabel(label: string): string {
  const key = label.trim().toLowerCase() || "object";
  return VIEWER_PALETTE[hashString(key) % VIEWER_PALETTE.length];
}

export interface HitBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

/**
 * Hit-test pixel-space boxes, preferring the smallest box under the point so
 * clicks inside nested boxes select the tighter one.
 */
export function hitTestBoxes(boxes: HitBox[], x: number, y: number): number | null {
  let bestIdx: number | null = null;
  let bestArea = Infinity;
  boxes.forEach((box, idx) => {
    if (x < box.x || y < box.y || x > box.x + box.width || y > box.y + box.height) return;
    const area = box.width * box.height;
    if (area <= bestArea) {
      bestArea = area;
      bestIdx = idx;
    }
  });
  return bestIdx;
}

export interface ParsedHud {
  fps: number | null;
  detected: number | null;
  status: string | null;
  raw: string;
}

/** Parse the backend's `FPS: 12 | DETECTED: 3`-style HUD strings (or HTML). */
export function parseHud(hud: string): ParsedHud {
  const raw = (hud || "").replace(/<[^>]*>/g, " ").replace(/\s+/g, " ").trim();
  const fpsMatch = raw.match(/FPS\s*[:=]\s*([\d.]+|--)/i);
  const detMatch = raw.match(/DETECTED\s*[:=]\s*(\d+)/i);
  const statusMatch = raw.match(/STATUS\s*[:=]\s*([^|]+)/i);
  const num = (value: string | undefined): number | null => {
    if (!value || value === "--") return null;
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  };
  return {
    fps: num(fpsMatch?.[1]),
    detected: num(detMatch?.[1]),
    status: statusMatch ? statusMatch[1].trim() : null,
    raw,
  };
}

/** Extract a filename-friendly name from a run label for compact selectors. */
export function formatRunOptionLabel(run: {
  label?: string;
  task?: string;
  total?: number;
  planned?: number;
  status?: string;
  started_at?: number;
  finished_at?: number | null;
}): string {
  const kind = run.task === "reclassification" ? "Reclass" : "Annotate";
  const parts: string[] = [];
  if (run.label) parts.push(run.label);
  else parts.push(kind);
  const count = run.total || run.planned || 0;
  if (count) parts.push(`${count} img`);
  const ts = run.finished_at || run.started_at;
  if (ts) {
    const d = new Date(ts * 1000);
    if (!Number.isNaN(d.getTime())) {
      parts.push(
        `${d.getMonth() + 1}/${d.getDate()} ${String(d.getHours()).padStart(2, "0")}:${String(
          d.getMinutes(),
        ).padStart(2, "0")}`,
      );
    }
  }
  if (run.task === "reclassification" || !run.label) parts.unshift(kind);
  return parts.join(" · ");
}
