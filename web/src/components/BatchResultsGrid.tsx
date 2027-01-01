import { useEffect, useMemo, useRef, useState } from "react";
import {
  CheckCircle2,
  CircleDashed,
  ImageOff,
  LayoutGrid,
  Rows3,
  Search,
  Square,
  X,
  XCircle,
} from "lucide-react";
import { batchImageUrl, withToken, type BatchBoxOverlay } from "../lib/api";
import { Badge, EmptyState, IconButton, Segmented, Select, TextInput } from "./ui";
import { colorForLabel } from "../lib/viewer";
import {
  collectClassCounts,
  selectReviewEntries,
  type ReviewEntry,
  type ReviewSort,
  type ReviewStatusFilter,
} from "../lib/batchReview";
import { cx } from "../lib/format";

const STATE_META: Record<string, { label: string; tone: string; icon: React.ReactNode }> = {
  queued: { label: "Queued", tone: "neutral", icon: <CircleDashed size={11} /> },
  running: { label: "Processing", tone: "warn", icon: <CircleDashed size={11} className="animate-spin" /> },
  done: { label: "Done", tone: "ok", icon: <CheckCircle2 size={11} /> },
  error: { label: "Failed", tone: "danger", icon: <XCircle size={11} /> },
  failed: { label: "Failed", tone: "danger", icon: <XCircle size={11} /> },
  cancelled: { label: "Cancelled", tone: "danger", icon: <Square size={11} /> },
};

function stateMeta(state?: string) {
  return STATE_META[state || "queued"] || { label: state || "Unknown", tone: "neutral", icon: <CircleDashed size={11} /> };
}

function Thumbnail({
  src,
  alt,
  boxes,
  showBoxes,
}: {
  src: string;
  alt: string;
  boxes: BatchBoxOverlay[];
  showBoxes: boolean;
}) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [natural, setNatural] = useState<{ w: number; h: number } | null>(null);
  const [size, setSize] = useState({ w: 0, h: 0 });
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    setFailed(false);
    setNatural(null);
  }, [src]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const update = () => setSize({ w: el.clientWidth, h: el.clientHeight });
    update();
    const observer = new ResizeObserver(update);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  let overlay: React.ReactNode = null;
  if (showBoxes && natural && size.w > 0 && size.h > 0 && boxes.length) {
    const scale = Math.min(size.w / natural.w, size.h / natural.h);
    const rw = natural.w * scale;
    const rh = natural.h * scale;
    const ox = (size.w - rw) / 2;
    const oy = (size.h - rh) / 2;
    overlay = (
      <svg
        className="pointer-events-none absolute"
        style={{ left: ox, top: oy, width: rw, height: rh }}
        viewBox="0 0 100 100"
        preserveAspectRatio="none"
        aria-hidden="true"
      >
        {boxes.map((box, i) => {
          const [x, y, w, h] = box.bbox;
          return (
            <rect
              key={`${box.label}-${i}`}
              x={x * 100}
              y={y * 100}
              width={Math.max(w * 100, 0.4)}
              height={Math.max(h * 100, 0.4)}
              fill="none"
              stroke={colorForLabel(box.label)}
              strokeWidth={2}
              vectorEffect="non-scaling-stroke"
            />
          );
        })}
      </svg>
    );
  }

  return (
    <div
      ref={containerRef}
      className="relative flex h-32 w-full items-center justify-center overflow-hidden"
      style={{ background: "var(--canvas-bg)" }}
    >
      {failed ? (
        <ImageOff size={22} style={{ color: "var(--muted)" }} />
      ) : (
        <img
          src={src}
          alt={alt}
          decoding="async"
          loading="lazy"
          className="h-full w-full object-contain"
          onLoad={(e) => {
            const img = e.currentTarget;
            if (img.naturalWidth && img.naturalHeight) {
              setNatural({ w: img.naturalWidth, h: img.naturalHeight });
            }
          }}
          onError={() => setFailed(true)}
        />
      )}
      {overlay}
      {showBoxes && boxes.length ? (
        <span
          className="absolute bottom-1 right-1 rounded px-1.5 py-0.5 text-[9px] font-bold"
          style={{ background: "rgba(8, 12, 10, 0.72)", color: "#fff" }}
        >
          {boxes.length} box{boxes.length === 1 ? "" : "es"}
        </span>
      ) : null}
    </div>
  );
}

export function BatchResultsGrid({
  runId,
  stems,
  registry,
  boxes,
  activeStem,
  onOpen,
}: {
  runId: string;
  stems: string[];
  registry: Map<string, { state: string; rounds_done: number; score: number | null }>;
  boxes: Record<string, BatchBoxOverlay[]>;
  activeStem: string | null;
  onOpen: (stem: string) => void;
}) {
  const [query, setQuery] = useState("");
  const [status, setStatus] = useState<ReviewStatusFilter>("all");
  const [minScore, setMinScore] = useState<number | null>(null);
  const [classFilter, setClassFilter] = useState<string | null>(null);
  const [sort, setSort] = useState<ReviewSort>("default");
  const [showBoxes, setShowBoxes] = useState(true);
  const [density, setDensity] = useState<"comfortable" | "compact">("comfortable");

  const entries = useMemo<ReviewEntry[]>(
    () =>
      stems.map((stem) => {
        const info = registry.get(stem);
        return {
          stem,
          state: info?.state || "queued",
          score: info?.score ?? null,
          roundsDone: info?.rounds_done || 0,
          boxes: boxes[stem] || [],
        };
      }),
    [stems, registry, boxes],
  );

  const classCounts = useMemo(() => collectClassCounts(entries), [entries]);

  const filtered = useMemo(
    () =>
      selectReviewEntries(entries, {
        query,
        status,
        minScore,
        classFilter,
        sort,
      }),
    [entries, query, status, minScore, classFilter, sort],
  );

  const activeFilters =
    (query.trim() !== "" ? 1 : 0) +
    (status !== "all" ? 1 : 0) +
    (minScore !== null ? 1 : 0) +
    (classFilter ? 1 : 0) +
    (sort !== "default" ? 1 : 0);

  const resetFilters = () => {
    setQuery("");
    setStatus("all");
    setMinScore(null);
    setClassFilter(null);
    setSort("default");
  };

  return (
    <div className="flex flex-col gap-3">
      <div
        className="flex flex-wrap items-center gap-2 rounded-xl border p-2"
        style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
      >
        <div className="relative min-w-[150px] flex-1">
          <Search
            size={13}
            className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2"
            style={{ color: "var(--muted)" }}
          />
          <TextInput
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter by filename…"
            aria-label="Filter by filename"
            className="!py-1.5 !pl-8 !text-xs"
          />
        </div>
        <Select
          aria-label="Filter by status"
          value={status}
          onChange={(e) => setStatus(e.target.value as ReviewStatusFilter)}
          className="!w-auto !py-1.5 !text-xs"
        >
          <option value="all">All statuses</option>
          <option value="done">Done</option>
          <option value="active">Running / queued</option>
          <option value="failed">Failed</option>
          <option value="pending">Pending</option>
        </Select>
        <Select
          aria-label="Minimum judge score"
          value={minScore === null ? "" : String(minScore)}
          onChange={(e) => setMinScore(e.target.value === "" ? null : Number(e.target.value))}
          className="!w-auto !py-1.5 !text-xs"
        >
          <option value="">Any score</option>
          <option value="5">Score ≥ 5</option>
          <option value="7">Score ≥ 7</option>
          <option value="8">Score ≥ 8</option>
          <option value="9">Score ≥ 9</option>
        </Select>
        <Select
          aria-label="Sort results"
          value={sort}
          onChange={(e) => setSort(e.target.value as ReviewSort)}
          className="!w-auto !py-1.5 !text-xs"
        >
          <option value="default">Source order</option>
          <option value="score">Score ↓</option>
          <option value="detections">Boxes ↓</option>
        </Select>
        <div className="flex items-center gap-1">
          <IconButton
            active={showBoxes}
            onClick={() => setShowBoxes((v) => !v)}
            title="Toggle box overlay on thumbnails"
            aria-label="Toggle box overlay on thumbnails"
          >
            <CheckCircle2 size={14} />
          </IconButton>
          <IconButton
            active={density === "compact"}
            onClick={() => setDensity((d) => (d === "compact" ? "comfortable" : "compact"))}
            title={density === "compact" ? "Show larger thumbnails" : "Show compact thumbnails"}
            aria-label="Toggle grid density"
          >
            {density === "compact" ? <LayoutGrid size={14} /> : <Rows3 size={14} />}
          </IconButton>
        </div>
        {activeFilters ? (
          <button
            type="button"
            onClick={resetFilters}
            className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] font-semibold"
            style={{ color: "var(--accent-fg)", background: "var(--accent-soft)" }}
          >
            <X size={11} /> Clear filters ({activeFilters})
          </button>
        ) : null}
      </div>

      {classCounts.length ? (
        <div className="scroll-thin flex items-center gap-1.5 overflow-x-auto pb-0.5">
          <span className="shrink-0 text-[11px] font-semibold" style={{ color: "var(--muted)" }}>
            Classes:
          </span>
          <button
            type="button"
            onClick={() => setClassFilter(null)}
            className="shrink-0 rounded-full border px-2 py-0.5 text-[10.5px] font-semibold"
            style={{
              borderColor: !classFilter ? "var(--accent)" : "var(--border)",
              background: !classFilter ? "var(--accent-soft)" : "var(--surface-2)",
              color: !classFilter ? "var(--accent-fg)" : "var(--muted)",
            }}
          >
            All
          </button>
          {classCounts.slice(0, 14).map(({ label, count }) => {
            const active = classFilter === label;
            return (
              <button
                key={label}
                type="button"
                onClick={() => setClassFilter(active ? null : label)}
                className="inline-flex shrink-0 items-center gap-1 rounded-full border px-2 py-0.5 text-[10.5px] font-semibold"
                style={{
                  borderColor: active ? colorForLabel(label) : "var(--border)",
                  background: active ? "var(--surface)" : "var(--surface-2)",
                  color: "var(--text-soft)",
                }}
              >
                <span
                  className="inline-block h-2 w-2 rounded-full"
                  style={{ background: colorForLabel(label) }}
                />
                {label}
                <span style={{ color: "var(--muted)" }}>{count}</span>
              </button>
            );
          })}
        </div>
      ) : null}

      {filtered.length ? (
        <div
          className={cx(
            "scroll-thin grid max-h-[600px] gap-3 overflow-auto pr-1",
            density === "compact"
              ? "grid-cols-3 sm:grid-cols-4 lg:grid-cols-5"
              : "grid-cols-2 sm:grid-cols-3",
          )}
        >
          {filtered.map((entry) => {
            const m = stateMeta(entry.state);
            const thumbUrl = withToken(
              batchImageUrl(runId, entry.stem, {
                maxEdge: density === "compact" ? 220 : 360,
                cacheKey: `${entry.state}-${entry.roundsDone}`,
              }),
            );
            return (
              <button
                key={entry.stem}
                type="button"
                onClick={() => onOpen(entry.stem)}
                className="group overflow-hidden rounded-xl border text-left transition-shadow hover:shadow-md"
                style={{
                  borderColor: "var(--border)",
                  background: "var(--surface)",
                  boxShadow:
                    activeStem === entry.stem
                      ? "0 0 0 2px color-mix(in srgb, var(--accent) 45%, transparent)"
                      : undefined,
                }}
              >
                <div className="relative">
                  <Thumbnail
                    src={thumbUrl}
                    alt={entry.stem}
                    boxes={entry.boxes}
                    showBoxes={showBoxes}
                  />
                  <div className="absolute left-1.5 top-1.5">
                    <Badge tone={m.tone as "ok" | "warn" | "danger" | "neutral"}>
                      {m.icon}
                      {m.label}
                    </Badge>
                  </div>
                </div>
                <div className={cx("px-2", density === "compact" ? "py-1" : "py-1.5")}>
                  <div
                    className="truncate text-xs font-semibold"
                    style={{ color: "var(--text)" }}
                    title={entry.stem}
                  >
                    {entry.stem}
                  </div>
                  <div
                    className="flex items-center justify-between text-[10px]"
                    style={{ color: "var(--muted)" }}
                  >
                    <span>{entry.roundsDone ? `round ${entry.roundsDone}` : "—"}</span>
                    <span>
                      {entry.boxes.length ? `${entry.boxes.length} box` : ""}
                      {entry.score !== null ? ` · ${entry.score}/10` : ""}
                    </span>
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      ) : (
        <EmptyState
          icon={<Search size={22} />}
          title="No images match these filters"
          description="Try clearing the search, score or class filters."
        />
      )}
    </div>
  );
}
