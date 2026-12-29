import { useCallback, useEffect, useRef, useState } from "react";
import {
  Brush,
  Circle,
  Eraser,
  Hand,
  HelpCircle,
  Image as ImageIcon,
  ImagePlus,
  Maximize,
  Redo2,
  RotateCcw,
  Square,
  Trash2,
  Undo2,
  Upload,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { withToken } from "../lib/api";
import {
  boundsFromPoints,
  makeRegion,
  type Point,
  type Region,
} from "../lib/useRegionHistory";
import { cssColor, cx } from "../lib/format";
import { Button, EmptyState, IconButton } from "./ui";

type Tool = "box" | "ellipse" | "brush" | "erase" | "hand";

type Drawing =
  | { kind: "box" | "ellipse"; sx: number; sy: number; ex: number; ey: number }
  | { kind: "brush"; points: Point[] };

const MIN_ZOOM = 0.2;
const MAX_ZOOM = 15;

const TOOLS: { value: Tool; label: string; icon: typeof Square; key: string }[] = [
  { value: "box", label: "Box", icon: Square, key: "B" },
  { value: "ellipse", label: "Circle / ellipse", icon: Circle, key: "O" },
  { value: "brush", label: "Brush", icon: Brush, key: "P" },
  { value: "erase", label: "Eraser", icon: Eraser, key: "E" },
  { value: "hand", label: "Pan", icon: Hand, key: "H" },
];

/**
 * Canvas editor used by Draw & Recognize and Real-Time Draw. Accepts an image
 * data URL (or remote URL) and reports pixel-space regions drawn by the user.
 *
 * Coordinates are kept in the *natural* image pixel space so the API receives
 * the same numbers the Gradio canvas would send. Supports box, ellipse, brush,
 * eraser and pan tools, keyboard shortcuts, zoom/pan, drag-drop, clipboard
 * paste and sample loading.
 */
export function DrawCanvas({
  imageSrc,
  regions,
  onAdd,
  onRemove,
  onClear,
  onUndo,
  onRedo,
  canUndo,
  canRedo,
  onUpload,
  busy,
  height = 470,
  embedded = false,
}: {
  imageSrc: string | null;
  regions: Region[];
  onAdd: (region: Region) => void;
  onRemove: (id: string) => void;
  onClear: () => void;
  onUndo: () => void;
  onRedo: () => void;
  canUndo: boolean;
  canRedo: boolean;
  onUpload: (file: File) => void;
  busy?: boolean;
  height?: number;
  embedded?: boolean;
}) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const imageRef = useRef<HTMLImageElement | null>(null);
  const panRef = useRef<{ sx: number; sy: number; panX: number; panY: number } | null>(null);
  const erasingRef = useRef(false);
  const spaceRef = useRef(false);
  const historyRef = useRef({ onUndo, onRedo, onClear, onRemove, canUndo, canRedo });
  historyRef.current = { onUndo, onRedo, onClear, onRemove, canUndo, canRedo };

  const [natural, setNatural] = useState({ w: 0, h: 0 });
  const [loaded, setLoaded] = useState(false);
  const [drawing, setDrawing] = useState<Drawing | null>(null);
  const [tool, setTool] = useState<Tool>("box");
  const [view, setView] = useState({ zoom: 1, panX: 0, panY: 0 });
  const [panning, setPanning] = useState(false);
  const [spaceDown, setSpaceDown] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [loadingSample, setLoadingSample] = useState(false);
  const [imgError, setImgError] = useState<string | null>(null);
  const [themeTick, setThemeTick] = useState(0);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [hoverId, setHoverId] = useState<string | null>(null);
  const [showHelp, setShowHelp] = useState(false);

  useEffect(() => {
    const observer = new MutationObserver(() => setThemeTick((n) => n + 1));
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (selectedId && !regions.some((r) => r.id === selectedId)) setSelectedId(null);
  }, [regions, selectedId]);

  useEffect(() => {
    if (!imageSrc) {
      imageRef.current = null;
      setLoaded(false);
      setNatural({ w: 0, h: 0 });
      setImgError(null);
      return;
    }
    setLoaded(false);
    setImgError(null);
    setDrawing(null);
    panRef.current = null;
    const img = new Image();
    img.decoding = "async";
    img.onload = () => {
      imageRef.current = img;
      setNatural({ w: img.naturalWidth, h: img.naturalHeight });
      setView({ zoom: 1, panX: 0, panY: 0 });
      setLoaded(true);
    };
    img.onerror = () => {
      imageRef.current = null;
      setLoaded(false);
      setImgError("Could not load that image.");
    };
    img.src = imageSrc;
    return () => {
      img.onload = null;
      img.onerror = null;
    };
  }, [imageSrc]);

  const transform = useCallback(
    (rectW: number, rectH: number) => {
      const w = natural.w || 1;
      const h = natural.h || 1;
      const base = Math.min(rectW / w, rectH / h);
      const scale = base * view.zoom;
      const ox = (rectW - w * scale) / 2 + view.panX;
      const oy = (rectH - h * scale) / 2 + view.panY;
      return { scale, ox, oy };
    },
    [natural, view],
  );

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
    const accent = cssColor("--accent", "#16a34a");
    const accentInk = cssColor("--accent-ink", "#ffffff");
    const accent2 = cssColor("--accent-2", "#15803d");
    const danger = cssColor("--danger", "#dc2626");
    const canvasBg = cssColor("--canvas-bg", "#f1f5f3");
    ctx.fillStyle = canvasBg;
    ctx.fillRect(0, 0, cw, ch);

    const w = natural.w || 1;
    const h = natural.h || 1;
    const { scale, ox, oy } = transform(cw, ch);
    const img = imageRef.current;
    if (img) ctx.drawImage(img, ox, oy, w * scale, h * scale);

    ctx.save();
    ctx.lineWidth = 2;
    ctx.font = "12px Inter Variable, Inter, sans-serif";
    ctx.textBaseline = "top";

    const drawLabel = (lx: number, ly: number, text: string) => {
      const tw = ctx.measureText(text).width + 10;
      ctx.fillStyle = accent;
      ctx.fillRect(lx, ly, tw, 18);
      ctx.fillStyle = accentInk;
      ctx.fillText(text, lx + 5, ly + 3);
    };

    regions.forEach((region, index) => {
      const x = ox + region.x1 * scale;
      const y = oy + region.y1 * scale;
      const rw = (region.x2 - region.x1) * scale;
      const rh = (region.y2 - region.y1) * scale;
      const isSelected = selectedId === region.id;
      const isHovered = hoverId === region.id && tool === "erase";
      ctx.strokeStyle = isHovered ? danger : accent;
      ctx.fillStyle = isHovered ? danger : accent;
      ctx.lineWidth = isSelected ? 3 : 2;
      if (region.kind === "ellipse") {
        ctx.globalAlpha = isSelected ? 0.24 : 0.16;
        ctx.beginPath();
        ctx.ellipse(
          x + rw / 2,
          y + rh / 2,
          Math.max(rw / 2, 0.5),
          Math.max(rh / 2, 0.5),
          0,
          0,
          Math.PI * 2,
        );
        ctx.fill();
        ctx.globalAlpha = 1;
        ctx.stroke();
      } else if (region.kind === "brush" && region.points?.length) {
        ctx.beginPath();
        region.points.forEach((p, i) => {
          const px = ox + p.x * scale;
          const py = oy + p.y * scale;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.lineWidth = Math.max(2, 3 * Math.sqrt(view.zoom));
        ctx.stroke();
      } else {
        ctx.globalAlpha = isSelected ? 0.24 : 0.16;
        ctx.fillRect(x, y, rw, rh);
        ctx.globalAlpha = 1;
        ctx.strokeRect(x, y, rw, rh);
      }
      if (isSelected) {
        ctx.save();
        ctx.setLineDash([4, 3]);
        ctx.lineWidth = 1;
        ctx.strokeRect(x - 3, y - 3, rw + 6, rh + 6);
        ctx.restore();
      }
      drawLabel(x, y, String(index + 1));
    });

    if (drawing) {
      ctx.lineWidth = 2;
      ctx.strokeStyle = accent2;
      ctx.fillStyle = accent2;
      if (drawing.kind === "brush") {
        ctx.beginPath();
        drawing.points.forEach((p, i) => {
          const px = ox + p.x * scale;
          const py = oy + p.y * scale;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
      } else {
        const x = ox + Math.min(drawing.sx, drawing.ex) * scale;
        const y = oy + Math.min(drawing.sy, drawing.ey) * scale;
        const rw = Math.abs(drawing.ex - drawing.sx) * scale;
        const rh = Math.abs(drawing.ey - drawing.sy) * scale;
        ctx.setLineDash([6, 4]);
        if (drawing.kind === "ellipse") {
          ctx.globalAlpha = 0.12;
          ctx.beginPath();
          ctx.ellipse(
            x + rw / 2,
            y + rh / 2,
            Math.max(rw / 2, 0.5),
            Math.max(rh / 2, 0.5),
            0,
            0,
            Math.PI * 2,
          );
          ctx.fill();
          ctx.globalAlpha = 1;
          ctx.stroke();
        } else {
          ctx.globalAlpha = 0.12;
          ctx.fillRect(x, y, rw, rh);
          ctx.globalAlpha = 1;
          ctx.strokeRect(x, y, rw, rh);
        }
        ctx.setLineDash([]);
      }
    }
    ctx.restore();
  }, [drawing, hoverId, natural, regions, selectedId, themeTick, tool, transform, view.zoom]);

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
      const w = natural.w || 1;
      const h = natural.h || 1;
      setView((prev) => {
        const nextZoom = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, prev.zoom * factor));
        if (nextZoom === prev.zoom) return prev;
        const base = Math.min(rect.width / w, rect.height / h);
        const prevScale = base * prev.zoom;
        const prevOx = (rect.width - w * prevScale) / 2 + prev.panX;
        const prevOy = (rect.height - h * prevScale) / 2 + prev.panY;
        const ix = (cx - prevOx) / prevScale;
        const iy = (cy - prevOy) / prevScale;
        const nextScale = base * nextZoom;
        return {
          zoom: nextZoom,
          panX: cx - (rect.width - w * nextScale) / 2 - ix * nextScale,
          panY: cy - (rect.height - h * nextScale) / 2 - iy * nextScale,
        };
      });
    },
    [natural],
  );

  useEffect(() => {
    const wrap = wrapRef.current;
    if (!wrap) return;
    const onWheel = (e: WheelEvent) => {
      if (!imageRef.current) return;
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
      zoomAt(factor, e.clientX, e.clientY);
    };
    wrap.addEventListener("wheel", onWheel, { passive: false });
    return () => wrap.removeEventListener("wheel", onWheel);
  }, [zoomAt]);

  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const item of Array.from(items)) {
        if (item.type.startsWith("image/")) {
          const file = item.getAsFile();
          if (file) {
            e.preventDefault();
            onUpload(file);
            break;
          }
        }
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [onUpload]);

  // Keyboard shortcuts (ignored while typing in form fields).
  useEffect(() => {
    const isTyping = (target: EventTarget | null) => {
      const el = target as HTMLElement | null;
      if (!el) return false;
      const tag = el.tagName;
      return (
        tag === "INPUT" ||
        tag === "TEXTAREA" ||
        tag === "SELECT" ||
        el.isContentEditable
      );
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (isTyping(e.target)) return;
      const meta = e.ctrlKey || e.metaKey;
      if (e.code === "Space") {
        if (!spaceRef.current) {
          spaceRef.current = true;
          setSpaceDown(true);
        }
        if (document.activeElement === wrapRef.current) e.preventDefault();
        return;
      }
      if (meta && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (e.shiftKey) {
          if (historyRef.current.canRedo) historyRef.current.onRedo();
        } else if (historyRef.current.canUndo) {
          historyRef.current.onUndo();
        }
        return;
      }
      if (meta && e.key.toLowerCase() === "y") {
        e.preventDefault();
        if (historyRef.current.canRedo) historyRef.current.onRedo();
        return;
      }
      if (meta) return;
      const key = e.key.toLowerCase();
      if (key === "b") setTool("box");
      else if (key === "o") setTool("ellipse");
      else if (key === "p") setTool("brush");
      else if (key === "e") setTool("erase");
      else if (key === "h") setTool("hand");
      else if (key === "?") setShowHelp((v) => !v);
      else if (e.key === "Delete" || e.key === "Backspace") {
        if (selectedId) {
          e.preventDefault();
          historyRef.current.onRemove(selectedId);
        }
      } else if (e.key === "Escape") {
        setSelectedId(null);
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === "Space") {
        spaceRef.current = false;
        setSpaceDown(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
    };
  }, [selectedId]);

  const toImage = (clientX: number, clientY: number) => {
    const wrap = wrapRef.current;
    if (!wrap) return { x: 0, y: 0 };
    const rect = wrap.getBoundingClientRect();
    const w = natural.w || 1;
    const h = natural.h || 1;
    const { scale, ox, oy } = transform(rect.width, rect.height);
    const x = (clientX - rect.left - ox) / scale;
    const y = (clientY - rect.top - oy) / scale;
    return {
      x: Math.max(0, Math.min(w, x)),
      y: Math.max(0, Math.min(h, y)),
    };
  };

  const hitTest = (x: number, y: number) => {
    for (let i = regions.length - 1; i >= 0; i -= 1) {
      const r = regions[i];
      if (x >= r.x1 && x <= r.x2 && y >= r.y1 && y <= r.y2) return r.id;
    }
    return null;
  };

  const onPointerDown = (e: React.PointerEvent) => {
    if (!loaded) return;
    if (e.button === 1 || tool === "hand" || spaceRef.current) {
      if (e.button === 1) e.preventDefault();
      if (e.button === 1 || e.button === 0) {
        (e.currentTarget as HTMLElement).setPointerCapture?.(e.pointerId);
        panRef.current = { sx: e.clientX, sy: e.clientY, panX: view.panX, panY: view.panY };
        setPanning(true);
      }
      return;
    }
    if (e.button !== 0) return;
    const { x, y } = toImage(e.clientX, e.clientY);
    if (tool === "erase") {
      erasingRef.current = true;
      (e.currentTarget as HTMLElement).setPointerCapture?.(e.pointerId);
      const id = hitTest(x, y);
      if (id) onRemove(id);
      return;
    }
    (e.currentTarget as HTMLElement).setPointerCapture?.(e.pointerId);
    if (tool === "brush") {
      setDrawing({ kind: "brush", points: [{ x, y }] });
    } else {
      setDrawing({ kind: tool, sx: x, sy: y, ex: x, ey: y });
    }
  };

  const onPointerMove = (e: React.PointerEvent) => {
    const pan = panRef.current;
    if (pan) {
      setView((prev) => ({
        ...prev,
        panX: pan.panX + (e.clientX - pan.sx),
        panY: pan.panY + (e.clientY - pan.sy),
      }));
      return;
    }
    if (!loaded) return;
    if (tool === "erase" && !drawing) {
      const { x, y } = toImage(e.clientX, e.clientY);
      const id = hitTest(x, y);
      setHoverId(id);
      if (erasingRef.current) {
        if (id) onRemove(id);
      }
      return;
    }
    if (!drawing) return;
    const { x, y } = toImage(e.clientX, e.clientY);
    setDrawing((prev) => {
      if (!prev) return prev;
      if (prev.kind === "brush") {
        const last = prev.points[prev.points.length - 1];
        if (last && Math.hypot(x - last.x, y - last.y) < 1) return prev;
        return { ...prev, points: [...prev.points, { x, y }] };
      }
      return { ...prev, ex: x, ey: y };
    });
  };

  const onPointerUp = (e: React.PointerEvent) => {
    if (panRef.current) {
      panRef.current = null;
      setPanning(false);
      return;
    }
    erasingRef.current = false;
    if (!drawing) return;
    if (drawing.kind === "brush") {
      if (drawing.points.length >= 2) {
        const b = boundsFromPoints(drawing.points);
        if (Math.max(b.x2 - b.x1, b.y2 - b.y1) >= 4) {
          onAdd(
            makeRegion(b.x1, b.y1, b.x2, b.y2, {
              kind: "brush",
              points: drawing.points,
            }),
          );
          setSelectedId(null);
        }
      }
    } else {
      const dx = Math.abs(drawing.ex - drawing.sx);
      const dy = Math.abs(drawing.ey - drawing.sy);
      if (dx >= 6 && dy >= 6) {
        onAdd(
          makeRegion(drawing.sx, drawing.sy, drawing.ex, drawing.ey, {
            kind: drawing.kind,
          }),
        );
        setSelectedId(null);
      } else {
        // A click without a drag selects the region under the cursor.
        const point = toImage(e.clientX, e.clientY);
        setSelectedId(hitTest(point.x, point.y));
      }
    }
    setDrawing(null);
  };

  const pickFile = () => fileRef.current?.click();

  const loadSample = async () => {
    setLoadingSample(true);
    try {
      const res = await fetch(withToken("/api/sample-image"), { credentials: "include" });
      if (!res.ok) throw new Error("Sample image unavailable.");
      const blob = await res.blob();
      onUpload(new File([blob], "sample.png", { type: blob.type || "image/png" }));
    } catch {
      setImgError("Could not load the sample image.");
    } finally {
      setLoadingSample(false);
    }
  };

  const dropFiles = (e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    const file = Array.from(e.dataTransfer.files || []).find((f) => f.type.startsWith("image/"));
    if (file) onUpload(file);
  };

  const selectedIndex = regions.findIndex((r) => r.id === selectedId);
  const cursor = !loaded
    ? "default"
    : panning
      ? "grabbing"
      : tool === "hand" || spaceDown
        ? "grab"
        : tool === "erase"
          ? "crosshair"
          : "crosshair";

  return (
    <div className={cx("flex flex-col overflow-hidden", !embedded && "panel")}>
      <div
        className="flex flex-wrap items-center justify-between gap-2 border-b px-3 py-2"
        style={{ borderColor: "var(--border)" }}
      >
        <div className="flex items-center gap-2">
          <span
            className="text-xs font-bold uppercase tracking-wider"
            style={{ color: "var(--muted)" }}
          >
            Draw regions
          </span>
          <span className="chip">{regions.length}</span>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <div className="segmented" style={{ padding: 3 }}>
            {TOOLS.map(({ value, label, icon: Icon, key }) => (
              <button
                key={value}
                type="button"
                className={tool === value ? "active" : ""}
                onClick={() => setTool(value)}
                title={`${label} (${key})`}
                aria-label={label}
                aria-pressed={tool === value}
              >
                <Icon size={14} />
              </button>
            ))}
          </div>
          <IconButton onClick={onUndo} disabled={!canUndo} title="Undo (Ctrl+Z)" aria-label="Undo">
            <Undo2 size={14} />
          </IconButton>
          <IconButton
            onClick={onRedo}
            disabled={!canRedo}
            title="Redo (Ctrl+Shift+Z)"
            aria-label="Redo"
          >
            <Redo2 size={14} />
          </IconButton>
          <IconButton
            onClick={onClear}
            disabled={!regions.length}
            title="Clear all"
            aria-label="Clear all regions"
          >
            <Trash2 size={14} />
          </IconButton>
          <div className="segmented" style={{ padding: 3 }}>
            <button type="button" onClick={() => zoomAt(1 / 1.2)} title="Zoom out" aria-label="Zoom out">
              <ZoomOut size={14} />
            </button>
            <span
              className="flex min-w-[42px] items-center justify-center px-1 text-[11px] font-bold tabular-nums"
              style={{ color: "var(--muted)" }}
            >
              {Math.round(view.zoom * 100)}%
            </span>
            <button type="button" onClick={() => zoomAt(1.2)} title="Zoom in" aria-label="Zoom in">
              <ZoomIn size={14} />
            </button>
            <button
              type="button"
              onClick={() => setView({ zoom: 1, panX: 0, panY: 0 })}
              title="Fit to viewport"
              aria-label="Fit to viewport"
            >
              <Maximize size={14} />
            </button>
          </div>
          <div className="relative">
            <IconButton
              onClick={() => setShowHelp((v) => !v)}
              title="Keyboard shortcuts"
              aria-label="Keyboard shortcuts"
              active={showHelp}
            >
              <HelpCircle size={14} />
            </IconButton>
            {showHelp ? (
              <div
                className="panel absolute right-0 top-10 z-30 w-64 p-3 text-[11px]"
                style={{ borderColor: "var(--border)" }}
              >
                <div className="mb-2 text-xs font-bold" style={{ color: "var(--text)" }}>
                  Keyboard shortcuts
                </div>
                <div className="flex flex-col gap-1" style={{ color: "var(--muted)" }}>
                  <div className="flex justify-between"><span>Box tool</span><span className="kbd">B</span></div>
                  <div className="flex justify-between"><span>Ellipse tool</span><span className="kbd">O</span></div>
                  <div className="flex justify-between"><span>Brush tool</span><span className="kbd">P</span></div>
                  <div className="flex justify-between"><span>Eraser</span><span className="kbd">E</span></div>
                  <div className="flex justify-between"><span>Pan tool</span><span className="kbd">H</span></div>
                  <div className="flex justify-between"><span>Temporary pan</span><span className="kbd">Space</span></div>
                  <div className="flex justify-between"><span>Undo / Redo</span><span className="kbd">Ctrl+Z</span></div>
                  <div className="flex justify-between"><span>Delete selected</span><span className="kbd">Del</span></div>
                </div>
              </div>
            ) : null}
          </div>
          <Button variant="ghost" onClick={pickFile} loading={busy} className="!px-2.5 !py-1.5 text-xs">
            <Upload size={14} /> Upload
          </Button>
          <Button
            variant="ghost"
            onClick={() => void loadSample()}
            loading={loadingSample}
            className="!px-2.5 !py-1.5 text-xs"
          >
            <ImageIcon size={14} /> Sample
          </Button>
          <input
            ref={fileRef}
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) onUpload(file);
              e.target.value = "";
            }}
          />
        </div>
      </div>

      <div
        ref={wrapRef}
        tabIndex={0}
        aria-label="Drawing canvas"
        className={cx("relative min-h-[300px] flex-1 touch-none outline-none")}
        style={{
          height,
          cursor,
          boxShadow: dragOver
            ? "0 0 0 2px color-mix(in srgb, var(--accent) 55%, transparent) inset"
            : undefined,
        }}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerLeave={() => {
          erasingRef.current = false;
          setHoverId(null);
          if (!panning) setDrawing(null);
        }}
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={dropFiles}
      >
        <canvas ref={canvasRef} className="block h-full w-full" />
        {dragOver ? (
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
            <div
              className="rounded-xl px-4 py-2 text-xs font-bold"
              style={{
                background: "var(--surface)",
                color: "var(--accent)",
                border: "1px solid var(--border)",
              }}
            >
              Drop image to load
            </div>
          </div>
        ) : null}
        {!loaded ? (
          <div className="absolute inset-0 flex items-center justify-center">
            <EmptyState
              icon={imgError ? <ImagePlus size={26} /> : <Square size={28} />}
              title={imgError || (imageSrc ? "Loading image…" : "Upload an image to start")}
              description={
                imageSrc
                  ? undefined
                  : "Drag & drop a photo, paste from the clipboard (Ctrl+V), or pick a file — then draw boxes, circles or brush strokes over each object."
              }
              action={
                !imageSrc ? (
                  <div className="flex flex-wrap items-center justify-center gap-2">
                    <Button variant="primary" onClick={pickFile}>
                      <Upload size={15} /> Choose image
                    </Button>
                    <Button
                      variant="ghost"
                      onClick={() => void loadSample()}
                      loading={loadingSample}
                    >
                      <ImageIcon size={15} /> Load sample
                    </Button>
                  </div>
                ) : undefined
              }
            />
          </div>
        ) : null}
      </div>

      <div
        className="flex flex-wrap items-center justify-between gap-2 border-t px-3 py-2 text-[11px]"
        style={{ borderColor: "var(--border)", color: "var(--muted)" }}
      >
        <span className="flex flex-wrap items-center gap-1.5">
          <span>
            Drag to draw · Space or middle-drag to pan · scroll to zoom
          </span>
          {selectedIndex >= 0 ? (
            <span
              className="rounded-md px-1.5 py-0.5 font-semibold"
              style={{ background: "var(--accent-soft)", color: "var(--accent-fg)" }}
            >
              Region {selectedIndex + 1} selected · Delete to remove
            </span>
          ) : null}
        </span>
        <span>{natural.w && natural.h ? `${natural.w} × ${natural.h}px` : "—"}</span>
      </div>
    </div>
  );
}
