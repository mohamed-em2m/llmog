import { useCallback, useEffect, useRef, useState } from "react";
import {
  Eraser,
  ImagePlus,
  MousePointerSquareDashed,
  Redo2,
  Trash2,
  Undo2,
  Upload,
} from "lucide-react";
import { makeRegion, type Region } from "../lib/useRegionHistory";
import { Button, EmptyState, IconButton } from "./ui";

/**
 * Canvas editor used by Draw & Recognize. Accepts an image data URL (or remote
 * URL) and reports pixel-space regions drawn by the user.
 *
 * Coordinates are kept in the *natural* image pixel space so the API receives
 * the same numbers the Gradio canvas would send.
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
}) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const imageRef = useRef<HTMLImageElement | null>(null);
  const [natural, setNatural] = useState({ w: 0, h: 0 });
  const [loaded, setLoaded] = useState(false);
  const [drawing, setDrawing] = useState<{ sx: number; sy: number; ex: number; ey: number } | null>(
    null,
  );
  const [mode, setMode] = useState<"draw" | "erase">("draw");
  const [imgError, setImgError] = useState<string | null>(null);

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
    const img = new Image();
    img.decoding = "async";
    img.onload = () => {
      imageRef.current = img;
      setNatural({ w: img.naturalWidth, h: img.naturalHeight });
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
    ctx.fillStyle = "#0d0b09";
    ctx.fillRect(0, 0, cw, ch);

    const w = natural.w || 1;
    const h = natural.h || 1;
    const scale = Math.min(cw / w, ch / h);
    const ox = (cw - w * scale) / 2;
    const oy = (ch - h * scale) / 2;

    const img = imageRef.current;
    if (img) ctx.drawImage(img, ox, oy, w * scale, h * scale);

    ctx.save();
    ctx.lineWidth = 2;
    ctx.font = "12px Inter, sans-serif";
    ctx.textBaseline = "top";

    regions.forEach((region, index) => {
      const x = ox + region.x1 * scale;
      const y = oy + region.y1 * scale;
      const rw = (region.x2 - region.x1) * scale;
      const rh = (region.y2 - region.y1) * scale;
      ctx.strokeStyle = "#e8622a";
      ctx.fillStyle = "rgba(232, 98, 42, 0.16)";
      ctx.fillRect(x, y, rw, rh);
      ctx.strokeRect(x, y, rw, rh);
      const label = String(index + 1);
      const tw = ctx.measureText(label).width + 10;
      ctx.fillStyle = "#e8622a";
      ctx.fillRect(x, y, tw, 18);
      ctx.fillStyle = "#fff";
      ctx.fillText(label, x + 5, y + 3);
    });

    if (drawing) {
      const x = ox + Math.min(drawing.sx, drawing.ex) * scale;
      const y = oy + Math.min(drawing.sy, drawing.ey) * scale;
      const rw = Math.abs(drawing.ex - drawing.sx) * scale;
      const rh = Math.abs(drawing.ey - drawing.sy) * scale;
      ctx.setLineDash([6, 4]);
      ctx.strokeStyle = "#f5c842";
      ctx.strokeRect(x, y, rw, rh);
      ctx.setLineDash([]);
    }
    ctx.restore();
  }, [drawing, natural, regions]);

  useEffect(() => {
    draw();
    const wrap = wrapRef.current;
    if (!wrap) return;
    const observer = new ResizeObserver(() => draw());
    observer.observe(wrap);
    return () => observer.disconnect();
  }, [draw]);

  const toImage = (clientX: number, clientY: number) => {
    const wrap = wrapRef.current;
    if (!wrap) return { x: 0, y: 0 };
    const rect = wrap.getBoundingClientRect();
    const w = natural.w || 1;
    const h = natural.h || 1;
    const scale = Math.min(rect.width / w, rect.height / h);
    const ox = (rect.width - w * scale) / 2;
    const oy = (rect.height - h * scale) / 2;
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
    const { x, y } = toImage(e.clientX, e.clientY);
    if (mode === "erase") {
      const id = hitTest(x, y);
      if (id) onRemove(id);
      return;
    }
    (e.target as HTMLElement).setPointerCapture?.(e.pointerId);
    setDrawing({ sx: x, sy: y, ex: x, ey: y });
  };
  const onPointerMove = (e: React.PointerEvent) => {
    if (!drawing) return;
    const { x, y } = toImage(e.clientX, e.clientY);
    setDrawing((prev) => (prev ? { ...prev, ex: x, ey: y } : prev));
  };
  const onPointerUp = () => {
    if (!drawing) return;
    const dx = Math.abs(drawing.ex - drawing.sx);
    const dy = Math.abs(drawing.ey - drawing.sy);
    if (dx >= 6 && dy >= 6) {
      onAdd(makeRegion(drawing.sx, drawing.sy, drawing.ex, drawing.ey));
    }
    setDrawing(null);
  };

  const pickFile = () => fileRef.current?.click();

  return (
    <div className="panel flex flex-col overflow-hidden">
      <div
        className="flex flex-wrap items-center justify-between gap-2 border-b px-3 py-2"
        style={{ borderColor: "var(--border)" }}
      >
        <div className="flex items-center gap-2">
          <span className="text-xs font-bold uppercase tracking-wider" style={{ color: "var(--muted)" }}>
            Draw regions
          </span>
          <span className="chip">{regions.length}</span>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <div className="segmented" style={{ padding: 3 }}>
            <button
              type="button"
              className={mode === "draw" ? "active" : ""}
              onClick={() => setMode("draw")}
              title="Draw boxes"
            >
              <MousePointerSquareDashed size={14} />
            </button>
            <button
              type="button"
              className={mode === "erase" ? "active" : ""}
              onClick={() => setMode("erase")}
              title="Erase boxes"
            >
              <Eraser size={14} />
            </button>
          </div>
          <IconButton onClick={onUndo} disabled={!canUndo} title="Undo">
            <Undo2 size={14} />
          </IconButton>
          <IconButton onClick={onRedo} disabled={!canRedo} title="Redo">
            <Redo2 size={14} />
          </IconButton>
          <IconButton onClick={onClear} disabled={!regions.length} title="Clear all">
            <Trash2 size={14} />
          </IconButton>
          <Button variant="ghost" onClick={pickFile} loading={busy} className="!px-2.5 !py-1.5 text-xs">
            <Upload size={14} /> Upload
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
        className="relative min-h-[300px] flex-1 touch-none"
        style={{ height: 470, cursor: loaded ? (mode === "erase" ? "not-allowed" : "crosshair") : "default" }}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerLeave={onPointerUp}
      >
        <canvas ref={canvasRef} className="block h-full w-full" />
        {!loaded ? (
          <div className="absolute inset-0 flex items-center justify-center">
            <EmptyState
              icon={imgError ? <ImagePlus size={26} /> : <MousePointerSquareDashed size={28} />}
              title={imgError || (imageSrc ? "Loading image…" : "Upload an image to start")}
              description={
                imageSrc
                  ? undefined
                  : "Drop in a photo, then drag boxes over each object you want classified. Keep the image open while you draw."
              }
              action={
                !imageSrc ? (
                  <Button variant="primary" onClick={pickFile}>
                    <Upload size={15} /> Choose image
                  </Button>
                ) : undefined
              }
            />
          </div>
        ) : null}
      </div>

      <div
        className="flex items-center justify-between gap-2 border-t px-3 py-2 text-[11px]"
        style={{ borderColor: "var(--border)", color: "var(--muted)" }}
      >
        <span>Drag to add a region · click a box in erase mode to remove it</span>
        <span>
          {natural.w && natural.h ? `${natural.w} × ${natural.h}px` : "—"}
        </span>
      </div>
    </div>
  );
}
