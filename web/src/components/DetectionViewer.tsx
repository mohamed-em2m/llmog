import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Check,
  Copy,
  Eye,
  EyeOff,
  List,
  Maximize2,
  RotateCcw,
  ScanSearch,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import type { Annotation } from "../lib/types";
import { cssColor, cx } from "../lib/format";
import { Badge, EmptyState, IconButton } from "./ui";

interface Props {
  imageUrl?: string | null;
  annotations: Annotation[];
  width?: number;
  height?: number;
  title?: string;
  emptyText?: string;
  className?: string;
  showList?: boolean;
  compact?: boolean;
}

const DEFAULT_COLORS = [
  "#FF3B30",
  "#2196F3",
  "#34C759",
  "#FF9500",
  "#AF52DE",
  "#00C7BE",
  "#FF2D55",
  "#8BC34A",
];

export function DetectionViewer({
  imageUrl,
  annotations,
  width,
  height,
  title = "Detections",
  emptyText = "No detections yet.",
  className,
  showList = true,
  compact,
}: Props) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imageRef = useRef<HTMLImageElement | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [natural, setNatural] = useState<{ w: number; h: number }>({
    w: width || 0,
    h: height || 0,
  });
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [showImage, setShowImage] = useState(true);
  const [showAnnotations, setShowAnnotations] = useState(true);
  const [threshold, setThreshold] = useState(0);
  const [listOpen, setListOpen] = useState(showList);
  const [maximized, setMaximized] = useState(false);
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const [selectedIdx, setSelectedIdx] = useState<number | null>(null);
  const [copied, setCopied] = useState(false);
  const [themeTick, setThemeTick] = useState(0);
  const dragRef = useRef<{ x: number; y: number; panX: number; panY: number } | null>(null);
  const activeIdx = selectedIdx ?? hoveredIdx;

  useEffect(() => {
    const observer = new MutationObserver(() => setThemeTick((n) => n + 1));
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
    return () => observer.disconnect();
  }, []);

  const dims = useMemo(() => {
    const w = natural.w || width || 1;
    const h = natural.h || height || 1;
    return { w, h };
  }, [natural, width, height]);

  useEffect(() => {
    if (!maximized) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMaximized(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [maximized]);

  useEffect(() => {
    if (!imageUrl) {
      imageRef.current = null;
      setLoaded(false);
      setNatural({ w: width || 0, h: height || 0 });
      return;
    }
    setLoaded(false);
    const img = new Image();
    img.decoding = "async";
    img.onload = () => {
      imageRef.current = img;
      setNatural({ w: img.naturalWidth, h: img.naturalHeight });
      setLoaded(true);
      setZoom(1);
      setPan({ x: 0, y: 0 });
    };
    img.onerror = () => {
      imageRef.current = null;
      setLoaded(false);
    };
    img.src = imageUrl;
    return () => {
      img.onload = null;
      img.onerror = null;
    };
  }, [imageUrl, width, height]);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    const wrap = wrapRef.current;
    if (!canvas || !wrap) return;
    const dpr = window.devicePixelRatio || 1;
    const cw = wrap.clientWidth;
    const ch = wrap.clientHeight;
    if (cw <= 0 || ch <= 0) return;
    canvas.width = Math.round(cw * dpr);
    canvas.height = Math.round(ch * dpr);
    canvas.style.width = `${cw}px`;
    canvas.style.height = `${ch}px`;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);
    const canvasBg = cssColor("--canvas-bg", "#f1f5f3");
    const canvasEmpty = cssColor("--canvas-empty", "#e6ece8");
    ctx.fillStyle = canvasBg;
    ctx.fillRect(0, 0, cw, ch);

    const base = Math.min(cw / dims.w, ch / dims.h);
    const scale = base * zoom;
    const drawW = dims.w * scale;
    const drawH = dims.h * scale;
    const ox = (cw - drawW) / 2 + pan.x;
    const oy = (ch - drawH) / 2 + pan.y;

    const img = imageRef.current;
    if (showImage && img) {
      ctx.drawImage(img, ox, oy, drawW, drawH);
    } else {
      ctx.fillStyle = canvasEmpty;
      ctx.fillRect(ox, oy, drawW, drawH);
    }

    if (!showAnnotations) return;
    const visible = annotations.filter(
      (a) => a.score === undefined || a.score >= threshold,
    );
    ctx.lineWidth = Math.max(2, Math.round(scale * 1.6));
    ctx.font = `${Math.max(11, Math.min(16, Math.round(12 * Math.sqrt(zoom))))}px Inter, sans-serif`;
    ctx.textBaseline = "top";
    visible.forEach((ann, index) => {
      const isFocused = activeIdx === null || activeIdx === index;
      const color = ann.color || DEFAULT_COLORS[index % DEFAULT_COLORS.length];
      const x = ox + ann.bbox.x * scale;
      const y = oy + ann.bbox.y * scale;
      const w = ann.bbox.width * scale;
      const h = ann.bbox.height * scale;
      ctx.save();
      ctx.globalAlpha = isFocused ? 1 : 0.28;
      ctx.lineWidth = activeIdx === index ? Math.max(3, Math.round(scale * 2.4)) : Math.max(2, Math.round(scale * 1.6));
      ctx.strokeStyle = color;
      ctx.strokeRect(x, y, w, h);
      const label =
        ann.score !== undefined
          ? `${ann.label} ${(ann.score * 100).toFixed(0)}%`
          : ann.label;
      const pad = 4;
      const textW = ctx.measureText(label).width;
      const labelH = 18;
      const ly = Math.max(oy, y - labelH);
      ctx.fillStyle = color;
      ctx.fillRect(x, ly, textW + pad * 2, labelH);
      ctx.fillStyle = "#fff";
      ctx.fillText(label, x + pad, ly + 3);
      ctx.restore();
    });
  }, [activeIdx, annotations, dims, pan, showAnnotations, showImage, themeTick, threshold, zoom]);

  useEffect(() => {
    draw();
    const wrap = wrapRef.current;
    if (!wrap) return;
    const observer = new ResizeObserver(() => draw());
    observer.observe(wrap);
    return () => observer.disconnect();
  }, [draw]);

  const onWheel = (e: React.WheelEvent) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
    setZoom((z) => Math.min(12, Math.max(0.2, z * factor)));
  };

  const onPointerDown = (e: React.PointerEvent) => {
    if (e.button !== 0 && e.button !== 1) return;
    (e.target as HTMLElement).setPointerCapture?.(e.pointerId);
    dragRef.current = { x: e.clientX, y: e.clientY, panX: pan.x, panY: pan.y };
    if (e.button === 1) e.preventDefault();
  };
  const onPointerMove = (e: React.PointerEvent) => {
    const drag = dragRef.current;
    if (!drag) return;
    setPan({ x: drag.panX + (e.clientX - drag.x), y: drag.panY + (e.clientY - drag.y) });
  };
  const onPointerUp = () => {
    dragRef.current = null;
  };

  const reset = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  };

  const visibleAnnotations = annotations.filter(
    (a) => a.score === undefined || a.score >= threshold,
  );
  const visibleCount = visibleAnnotations.length;

  const copyJson = async () => {
    try {
      await navigator.clipboard.writeText(JSON.stringify(visibleAnnotations, null, 2));
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      // ignore clipboard errors
    }
  };

  const body = (
    <div className={cx("panel overflow-hidden", maximized && "fixed inset-3 z-50 flex flex-col", className)}>
      <div
        className="flex flex-wrap items-center justify-between gap-2 border-b px-3 py-2"
        style={{ borderColor: "var(--border)" }}
      >
        <div className="flex items-center gap-2">
          <span className="text-xs font-bold uppercase tracking-wider" style={{ color: "var(--muted)" }}>
            {title}
          </span>
          <Badge tone={visibleCount ? "accent" : "neutral"}>{visibleCount} boxes</Badge>
        </div>
        <div className="flex items-center gap-1">
          <IconButton onClick={() => setShowImage((v) => !v)} title="Toggle base image">
            {showImage ? <Eye size={14} /> : <EyeOff size={14} />}
          </IconButton>
          <IconButton onClick={() => setShowAnnotations((v) => !v)} title="Toggle boxes">
            <ScanSearch size={14} />
          </IconButton>
          <IconButton onClick={() => setZoom((z) => Math.min(12, z * 1.2))} title="Zoom in">
            <ZoomIn size={14} />
          </IconButton>
          <IconButton onClick={() => setZoom((z) => Math.max(0.2, z / 1.2))} title="Zoom out">
            <ZoomOut size={14} />
          </IconButton>
          <span className="min-w-[38px] text-center text-[11px] font-semibold tabular-nums" style={{ color: "var(--muted)" }}>
            {Math.round(zoom * 100)}%
          </span>
          <IconButton onClick={copyJson} title="Copy visible annotations JSON">
            {copied ? <Check size={14} /> : <Copy size={14} />}
          </IconButton>
          <IconButton onClick={reset} title="Reset view">
            <RotateCcw size={14} />
          </IconButton>
          {showList ? (
            <IconButton onClick={() => setListOpen((v) => !v)} title="Annotation list">
              <List size={14} />
            </IconButton>
          ) : null}
          <IconButton onClick={() => setMaximized((v) => !v)} title="Maximize">
            <Maximize2 size={14} />
          </IconButton>
        </div>
      </div>
      <div className={cx("flex min-h-0", maximized ? "flex-1" : "")}>
        <div
          ref={wrapRef}
          className="relative min-h-0 flex-1 cursor-grab active:cursor-grabbing"
          style={{ height: maximized ? undefined : compact ? 300 : 470 }}
          onWheel={onWheel}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerLeave={onPointerUp}
        >
          <canvas ref={canvasRef} className="block h-full w-full" />
          {!loaded ? (
            <div className="absolute inset-0 flex items-center justify-center">
              <EmptyState
                icon={<ScanSearch size={26} />}
                title={imageUrl ? "Loading image…" : "No image selected"}
                description={imageUrl ? undefined : emptyText}
              />
            </div>
          ) : null}
        </div>
        {showList && listOpen ? (
          <div
            className="scroll-thin hidden w-[248px] shrink-0 overflow-auto border-l p-3 sm:block"
            style={{ borderColor: "var(--border)" }}
          >
            <div className="mb-2 flex items-center justify-between">
              <span className="label mb-0">Annotations</span>
              <span className="text-[11px] font-bold" style={{ color: "var(--muted)" }}>
                {visibleCount}/{annotations.length}
              </span>
            </div>
            {annotations.length ? (
              <div className="mb-3">
                <input
                  type="range"
                  min={0}
                  max={100}
                  value={Math.round(threshold * 100)}
                  onChange={(e) => setThreshold(Number(e.target.value) / 100)}
                />
                <div className="mt-1 flex justify-between text-[10px]" style={{ color: "var(--muted)" }}>
                  <span>Score filter</span>
                  <span>{Math.round(threshold * 100)}%</span>
                </div>
              </div>
            ) : null}
            <div className="flex flex-col gap-1.5">
              {annotations
                .filter((a) => a.score === undefined || a.score >= threshold)
                .map((ann, idx) => {
                  const isActive = activeIdx === idx;
                  return (
                  <button
                    type="button"
                    key={`${ann.label}-${idx}`}
                    onMouseEnter={() => setHoveredIdx(idx)}
                    onMouseLeave={() => setHoveredIdx(null)}
                    onClick={() => setSelectedIdx((prev) => (prev === idx ? null : idx))}
                    className="w-full rounded-lg border px-2 py-1.5 text-left transition-colors"
                    style={{
                      borderColor: isActive ? "var(--accent)" : "var(--border)",
                      background: isActive ? "var(--surface)" : "var(--surface-2)",
                    }}
                  >
                    <div className="flex items-center gap-2">
                      <span
                        className="h-2.5 w-2.5 shrink-0 rounded-full"
                        style={{
                          background: ann.color || DEFAULT_COLORS[idx % DEFAULT_COLORS.length],
                        }}
                      />
                      <span className="truncate text-xs font-semibold">{ann.label}</span>
                      {ann.score !== undefined ? (
                        <span className="ml-auto text-[10px] font-bold" style={{ color: "var(--muted)" }}>
                          {(ann.score * 100).toFixed(0)}%
                        </span>
                      ) : null}
                    </div>
                  </button>
                  );
                })}
              {visibleCount === 0 ? (
                <div className="py-3 text-center text-xs" style={{ color: "var(--muted)" }}>
                  {annotations.length ? "All boxes are below the score filter." : "No annotations."}
                </div>
              ) : null}
            </div>
          </div>
        ) : null}
      </div>
    </div>
  );

  return body;
}
