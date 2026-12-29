import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import {
  Check,
  Copy,
  Download,
  Eye,
  EyeOff,
  List,
  Maximize2,
  Minimize2,
  RotateCcw,
  ScanSearch,
  SlidersHorizontal,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import type { Annotation } from "../lib/types";
import { cssColor, cx } from "../lib/format";
import { colorForLabel, hitTestBoxes } from "../lib/viewer";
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

const MIN_ZOOM = 0.2;
const MAX_ZOOM = 12;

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
  const [thresholdOpen, setThresholdOpen] = useState(false);
  const [listOpen, setListOpen] = useState(showList);
  const [maximized, setMaximized] = useState(false);
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const [selectedIdx, setSelectedIdx] = useState<number | null>(null);
  const [copied, setCopied] = useState(false);
  const [themeTick, setThemeTick] = useState(0);
  const dragRef = useRef<{
    x: number;
    y: number;
    panX: number;
    panY: number;
    moved: boolean;
  } | null>(null);
  const activeIdx = selectedIdx ?? hoveredIdx;
  const [zoomStateRef, setZoomStateRef] = useState({ zoom, pan });
  zoomStateRef.zoom = zoom;
  zoomStateRef.pan = pan;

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
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    window.addEventListener("keydown", onKeyDown);
    return () => {
      document.body.style.overflow = prevOverflow;
      window.removeEventListener("keydown", onKeyDown);
    };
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

  const visibleAnnotations = useMemo(
    () => annotations.filter((a) => a.score === undefined || a.score >= threshold),
    [annotations, threshold],
  );
  const visibleCount = visibleAnnotations.length;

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
    ctx.font = `${Math.max(11, Math.min(16, Math.round(12 * Math.sqrt(zoom))))}px Inter Variable, Inter, sans-serif`;
    ctx.textBaseline = "top";
    const placedLabels: { x: number; y: number; w: number; h: number }[] = [];
    visible.forEach((ann, index) => {
      const isFocused = activeIdx === null || activeIdx === index;
      const color = colorForLabel(ann.label);
      const x = ox + ann.bbox.x * scale;
      const y = oy + ann.bbox.y * scale;
      const w = ann.bbox.width * scale;
      const h = ann.bbox.height * scale;
      ctx.save();
      ctx.globalAlpha = isFocused ? 1 : 0.28;
      ctx.lineWidth =
        activeIdx === index
          ? Math.max(3, Math.round(scale * 2.4))
          : Math.max(2, Math.round(scale * 1.6));
      ctx.strokeStyle = color;
      ctx.strokeRect(x, y, w, h);
      const label =
        ann.score !== undefined
          ? `${ann.label} ${(ann.score * 100).toFixed(0)}%`
          : ann.label;
      const pad = 4;
      const textW = ctx.measureText(label).width;
      const labelH = 18;
      const labelW = textW + pad * 2;
      let ly = Math.max(oy, y - labelH);
      // Nudge overlapping labels downwards so stacked boxes stay readable.
      for (let attempt = 0; attempt < 6; attempt += 1) {
        const clash = placedLabels.some(
          (p) =>
            Math.abs(p.x - x) < Math.min(p.w, labelW) &&
            ly < p.y + p.h &&
            ly + labelH > p.y,
        );
        if (!clash) break;
        ly += labelH + 1;
      }
      placedLabels.push({ x, y: ly, w: labelW, h: labelH });
      ctx.fillStyle = color;
      ctx.fillRect(x, ly, labelW, labelH);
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

  const zoomAt = useCallback(
    (factor: number, clientX?: number, clientY?: number) => {
      const wrap = wrapRef.current;
      if (!wrap) return;
      const rect = wrap.getBoundingClientRect();
      const cx = clientX !== undefined ? clientX - rect.left : rect.width / 2;
      const cy = clientY !== undefined ? clientY - rect.top : rect.height / 2;
      const w = dims.w || 1;
      const h = dims.h || 1;
      setZoom((prevZoom) => {
        const nextZoom = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, prevZoom * factor));
        if (nextZoom === prevZoom) return prevZoom;
        setPan((prevPan) => {
          const base = Math.min(rect.width / w, rect.height / h);
          const prevScale = base * prevZoom;
          const prevOx = (rect.width - w * prevScale) / 2 + prevPan.x;
          const prevOy = (rect.height - h * prevScale) / 2 + prevPan.y;
          const ix = (cx - prevOx) / prevScale;
          const iy = (cy - prevOy) / prevScale;
          const nextScale = base * nextZoom;
          return {
            x: cx - (rect.width - w * nextScale) / 2 - ix * nextScale,
            y: cy - (rect.height - h * nextScale) / 2 - iy * nextScale,
          };
        });
        return nextZoom;
      });
    },
    [dims],
  );

  // Native non-passive wheel listener so zooming never scrolls the page.
  useEffect(() => {
    const wrap = wrapRef.current;
    if (!wrap) return;
    const onWheel = (e: WheelEvent) => {
      if (!imageRef.current) return;
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
      zoomAt(factor, e.clientX, e.clientY);
    };
    wrap.addEventListener("wheel", onWheel, { passive: false });
    return () => wrap.removeEventListener("wheel", onWheel);
  }, [zoomAt, maximized]);

  const clientToImage = (clientX: number, clientY: number) => {
    const wrap = wrapRef.current;
    if (!wrap) return null;
    const rect = wrap.getBoundingClientRect();
    const base = Math.min(rect.width / dims.w, rect.height / dims.h);
    const scale = base * zoomStateRef.zoom;
    const ox = (rect.width - dims.w * scale) / 2 + zoomStateRef.pan.x;
    const oy = (rect.height - dims.h * scale) / 2 + zoomStateRef.pan.y;
    return {
      x: (clientX - rect.left - ox) / scale,
      y: (clientY - rect.top - oy) / scale,
    };
  };

  const onPointerDown = (e: React.PointerEvent) => {
    if (e.button !== 0 && e.button !== 1) return;
    (e.target as HTMLElement).setPointerCapture?.(e.pointerId);
    dragRef.current = {
      x: e.clientX,
      y: e.clientY,
      panX: pan.x,
      panY: pan.y,
      moved: false,
    };
    if (e.button === 1) e.preventDefault();
  };
  const onPointerMove = (e: React.PointerEvent) => {
    const drag = dragRef.current;
    if (!drag) return;
    const dx = e.clientX - drag.x;
    const dy = e.clientY - drag.y;
    if (!drag.moved && Math.hypot(dx, dy) > 4) drag.moved = true;
    if (drag.moved) {
      setPan({ x: drag.panX + dx, y: drag.panY + dy });
    }
  };
  const onPointerUp = (e: React.PointerEvent) => {
    const drag = dragRef.current;
    dragRef.current = null;
    if (!drag || drag.moved) return;
    const point = clientToImage(e.clientX, e.clientY);
    if (!point) return;
    const idx = hitTestBoxes(
      visibleAnnotations.map((a) => a.bbox),
      point.x,
      point.y,
    );
    setSelectedIdx((prev) => (idx === null ? null : prev === idx ? null : idx));
  };

  const reset = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  };

  const copyJson = async () => {
    try {
      await navigator.clipboard.writeText(JSON.stringify(visibleAnnotations, null, 2));
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      // ignore clipboard errors
    }
  };

  const downloadAnnotated = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const link = document.createElement("a");
    const safeTitle = (title || "annotations").toLowerCase().replace(/[^a-z0-9]+/g, "-");
    link.download = `${safeTitle}.png`;
    link.href = canvas.toDataURL("image/png");
    link.click();
  };

  const onViewportKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "+" || e.key === "=") {
      e.preventDefault();
      zoomAt(1.2);
    } else if (e.key === "-" || e.key === "_") {
      e.preventDefault();
      zoomAt(1 / 1.2);
    } else if (e.key === "0") {
      e.preventDefault();
      reset();
    } else if (e.key === "Escape") {
      setSelectedIdx(null);
    }
  };

  const body = (
    <div
      className={cx(
        "panel overflow-hidden",
        maximized && "fixed inset-2 z-50 flex flex-col shadow-2xl sm:inset-4",
        className,
      )}
    >
      <div
        className="relative flex flex-wrap items-center justify-between gap-2 border-b px-3 py-2"
        style={{ borderColor: "var(--border)" }}
      >
        <div className="flex min-w-0 items-center gap-2">
          <span
            className="truncate text-xs font-bold uppercase tracking-wider"
            style={{ color: "var(--muted)" }}
          >
            {title}
          </span>
          <Badge tone={visibleCount ? "accent" : "neutral"}>{visibleCount} boxes</Badge>
        </div>
        <div className="flex flex-wrap items-center gap-1">
          <IconButton
            active={showImage}
            onClick={() => setShowImage((v) => !v)}
            title="Toggle base image"
            aria-label="Toggle base image"
          >
            {showImage ? <Eye size={14} /> : <EyeOff size={14} />}
          </IconButton>
          <IconButton
            active={showAnnotations}
            onClick={() => setShowAnnotations((v) => !v)}
            title="Toggle boxes"
            aria-label="Toggle boxes"
          >
            <ScanSearch size={14} />
          </IconButton>
          {annotations.length ? (
            <div className="relative">
              <IconButton
                active={threshold > 0 || thresholdOpen}
                onClick={() => setThresholdOpen((v) => !v)}
                title="Score filter"
                aria-label="Score filter"
                aria-expanded={thresholdOpen}
              >
                <SlidersHorizontal size={14} />
              </IconButton>
              {thresholdOpen ? (
                <div
                  className="panel absolute right-0 top-9 z-30 w-56 p-3"
                  style={{ borderColor: "var(--border)" }}
                >
                  <div className="flex items-center justify-between text-[11px]" style={{ color: "var(--muted)" }}>
                    <span>Score filter</span>
                    <span className="font-bold tabular-nums" style={{ color: "var(--text)" }}>
                      {Math.round(threshold * 100)}%
                    </span>
                  </div>
                  <input
                    aria-label="Minimum score filter"
                    type="range"
                    min={0}
                    max={100}
                    value={Math.round(threshold * 100)}
                    onChange={(e) => setThreshold(Number(e.target.value) / 100)}
                    className="mt-2"
                  />
                  <div className="mt-1 flex justify-between text-[10px]" style={{ color: "var(--muted)" }}>
                    <span>{visibleCount} / {annotations.length} visible</span>
                    <button
                      type="button"
                      className="font-semibold underline"
                      onClick={() => setThreshold(0)}
                    >
                      Reset
                    </button>
                  </div>
                </div>
              ) : null}
            </div>
          ) : null}
          <IconButton onClick={() => zoomAt(1.2)} title="Zoom in" aria-label="Zoom in">
            <ZoomIn size={14} />
          </IconButton>
          <IconButton onClick={() => zoomAt(1 / 1.2)} title="Zoom out" aria-label="Zoom out">
            <ZoomOut size={14} />
          </IconButton>
          <span
            className="min-w-[38px] text-center text-[11px] font-semibold tabular-nums"
            style={{ color: "var(--muted)" }}
          >
            {Math.round(zoom * 100)}%
          </span>
          <IconButton onClick={copyJson} title="Copy visible annotations JSON" aria-label="Copy visible annotations JSON">
            {copied ? <Check size={14} /> : <Copy size={14} />}
          </IconButton>
          <IconButton onClick={downloadAnnotated} title="Download annotated image" aria-label="Download annotated image">
            <Download size={14} />
          </IconButton>
          <IconButton onClick={reset} title="Reset view" aria-label="Reset view">
            <RotateCcw size={14} />
          </IconButton>
          {showList ? (
            <IconButton
              active={listOpen}
              onClick={() => setListOpen((v) => !v)}
              title="Annotation list"
              aria-label="Toggle annotation list"
            >
              <List size={14} />
            </IconButton>
          ) : null}
          <IconButton
            onClick={() => setMaximized((v) => !v)}
            title={maximized ? "Restore" : "Maximize"}
            aria-label={maximized ? "Restore viewer" : "Maximize viewer"}
          >
            {maximized ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
          </IconButton>
        </div>
      </div>
      <div className={cx("relative flex min-h-0", maximized ? "flex-1" : "")}>
        <div
          ref={wrapRef}
          tabIndex={0}
          aria-label={`${title} viewport`}
          className="relative min-h-0 flex-1 cursor-grab touch-none outline-none active:cursor-grabbing"
          style={{ height: maximized ? undefined : compact ? 300 : 470 }}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerLeave={() => {
            dragRef.current = null;
          }}
          onKeyDown={onViewportKeyDown}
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
            className="scroll-thin absolute bottom-0 right-0 top-0 z-10 flex w-[228px] flex-col overflow-auto border-l p-3 shadow-xl sm:static sm:z-auto sm:w-[248px] sm:shrink-0 sm:shadow-none"
            style={{ borderColor: "var(--border)", background: "var(--surface)" }}
          >
            <div className="mb-2 flex items-center justify-between">
              <span className="label mb-0">Annotations</span>
              <span className="text-[11px] font-bold" style={{ color: "var(--muted)" }}>
                {visibleCount}/{annotations.length}
              </span>
            </div>
            <div className="flex flex-col gap-1.5">
              {visibleAnnotations.map((ann, idx) => {
                const isActive = activeIdx === idx;
                const color = colorForLabel(ann.label);
                return (
                  <button
                    type="button"
                    key={`${ann.label}-${idx}`}
                    onMouseEnter={() => setHoveredIdx(idx)}
                    onMouseLeave={() => setHoveredIdx(null)}
                    onClick={() => setSelectedIdx((prev) => (prev === idx ? null : idx))}
                    className="w-full rounded-lg border px-2 py-1.5 text-left transition-colors"
                    style={{
                      borderColor: isActive ? color : "var(--border)",
                      background: isActive ? "var(--surface)" : "var(--surface-2)",
                    }}
                  >
                    <div className="flex items-center gap-2">
                      <span
                        className="h-2.5 w-2.5 shrink-0 rounded-full"
                        style={{ background: color }}
                      />
                      <span className="truncate text-xs font-semibold">{ann.label}</span>
                      {ann.score !== undefined ? (
                        <span
                          className="ml-auto text-[10px] font-bold"
                          style={{ color: "var(--muted)" }}
                        >
                          {(ann.score * 100).toFixed(0)}%
                        </span>
                      ) : null}
                    </div>
                  </button>
                );
              })}
              {visibleCount === 0 ? (
                <div className="py-3 text-center text-xs" style={{ color: "var(--muted)" }}>
                  {annotations.length
                    ? "All boxes are below the score filter."
                    : "No annotations."}
                </div>
              ) : null}
            </div>
          </div>
        ) : null}
      </div>
    </div>
  );

  if (maximized) {
    return createPortal(
      <div className="fixed inset-0 z-50">
        <div
          className="absolute inset-0"
          style={{ background: "rgba(6, 12, 8, 0.62)", backdropFilter: "blur(3px)" }}
          onClick={() => setMaximized(false)}
        />
        <div className="relative h-full w-full p-0">{body}</div>
      </div>,
      document.body,
    );
  }
  return body;
}
