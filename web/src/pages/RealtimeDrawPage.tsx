import { useEffect, useRef, useState } from "react";
import { Camera, CameraOff, Play, RefreshCw, ScanEye, Sparkles, Upload } from "lucide-react";
import { useApp } from "../state/AppContext";
import { classifyRegions } from "../lib/api";
import type { CategoryStrategy, ClassifyResult, DrawSettings } from "../lib/types";
import { CategoryPanel, type CategoryValue } from "../components/CategoryPanel";
import { DrawCanvas } from "../components/DrawCanvas";
import { DetectionViewer } from "../components/DetectionViewer";
import { useRegionHistory, type Region } from "../lib/useRegionHistory";
import {
  Badge,
  Button,
  Card,
  CardHeader,
  EmptyState,
  Field,
  PageHeader,
  RangeField,
  Segmented,
  Select,
  Spinner,
  Toggle,
} from "../components/ui";
import { fileToDataUrl } from "../lib/format";

export function RealtimeDrawPage() {
  const { settings, meta, updateSettings, toast } = useApp();
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const captureRef = useRef<HTMLCanvasElement | null>(null);

  const [camOn, setCamOn] = useState(false);
  const [frozen, setFrozen] = useState<{ src: string; live: boolean } | null>(null);
  const [category, setCategory] = useState<CategoryValue | null>(null);
  const [draw, setDraw] = useState<DrawSettings | null>(null);
  const [result, setResult] = useState<ClassifyResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [autoRecognize, setAutoRecognize] = useState(false);
  const [stopOnFreeze, setStopOnFreeze] = useState(false);
  const history = useRegionHistory();
  const stopOnFreezeRef = useRef(false);
  stopOnFreezeRef.current = stopOnFreeze;

  useEffect(() => {
    if (!settings) return;
    setCategory(
      (prev) =>
        prev || {
          strategy: settings.draw.mode,
          preset: settings.draw.preset,
          classes: settings.draw.classes,
          definitions: settings.draw.definitions,
        },
    );
    setDraw((prev) => prev || { ...settings.draw });
  }, [settings]);

  const stopCamera = () => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setCamOn(false);
  };

  useEffect(() => stopCamera, []);

  const startCamera = async () => {
    if (!navigator.mediaDevices?.getUserMedia) {
      toast("Camera access requires HTTPS or localhost.", "error");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play().catch(() => undefined);
      }
      setCamOn(true);
    } catch (err) {
      toast(err instanceof Error ? err.message : "Camera access failed.", "error");
      stopCamera();
    }
  };

  const capture = () => {
    const video = videoRef.current;
    if (!video || !video.videoWidth) {
      toast("Start the camera first.", "error");
      return;
    }
    const maxEdge = 1600;
    const scale = Math.min(1, maxEdge / Math.max(video.videoWidth, video.videoHeight));
    const w = Math.round(video.videoWidth * scale);
    const h = Math.round(video.videoHeight * scale);
    if (!captureRef.current) captureRef.current = document.createElement("canvas");
    const canvas = captureRef.current;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, w, h);
    const src = canvas.toDataURL("image/jpeg", 0.92);
    setFrozen({ src, live: true });
    history.reset();
    setResult(null);
    if (stopOnFreezeRef.current) {
      stopCamera();
    }
  };

  const upload = async (file: File) => {
    try {
      const src = await fileToDataUrl(file);
      setFrozen({ src, live: false });
      history.reset();
      setResult(null);
    } catch (err) {
      toast(err instanceof Error ? err.message : "Could not read image.", "error");
    }
  };

  const recognize = async (regions: Region[]) => {
    if (!frozen || !category || !draw) return;
    if (!regions.length) {
      toast("Draw at least one region.", "error");
      return;
    }
    setBusy(true);
    setResult(null);
    try {
      await updateSettings({
        draw: { ...draw, mode: category.strategy, preset: category.preset, classes: category.classes, definitions: category.definitions },
      });
      const res = await classifyRegions({
        image_base64: frozen.src,
        regions: regions.map((r) => ({ x1: r.x1, y1: r.y1, x2: r.x2, y2: r.y2 })),
        classes: category.classes,
        definitions: category.definitions,
        mode: category.strategy as CategoryStrategy,
        confidence: draw.confidence,
        padding: draw.padding,
        request_mode: draw.request_mode,
      });
      setResult(res);
      toast("Recognition complete.", "success");
    } catch (err) {
      toast(err instanceof Error ? err.message : "Recognition failed.", "error");
    } finally {
      setBusy(false);
    }
  };

  const handleAdd = (region: Region) => {
    history.add(region);
    if (autoRecognize) void recognize([...history.regions, region]);
  };

  if (!settings || !meta || !category || !draw) {
    return (
      <div className="flex min-h-[40vh] items-center justify-center">
        <Spinner label="Loading realtime draw workspace…" />
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-5">
      <PageHeader
        icon={<ScanEye size={19} />}
        title="Real-Time Draw"
        subtitle={`Live capture + region classification · ${history.regions.length} region(s) drawn${
          frozen ? (frozen.live ? " · frozen frame" : " · uploaded image") : " · no frame captured"
        }`}
        actions={
          <>
            <Button
              variant={camOn ? "ghost" : "primary"}
              onClick={camOn ? stopCamera : startCamera}
            >
              {camOn ? <CameraOff size={15} /> : <Camera size={15} />}
              {camOn ? "Stop camera" : "Start camera"}
            </Button>
            <Button
              onClick={() => void recognize(history.regions)}
              loading={busy}
              disabled={!history.regions.length || !frozen}
            >
              <Play size={15} /> Recognize
            </Button>
          </>
        }
      />

      <div className="grid gap-5 xl:grid-cols-[minmax(0,1.35fr)_minmax(320px,420px)]">
      <div className="flex flex-col gap-4">
        <Card className="overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b px-3 py-2" style={{ borderColor: "var(--border)" }}>
            <div className="flex items-center gap-2">
              <ScanEye size={15} style={{ color: "var(--accent)" }} />
              <span className="text-xs font-bold uppercase tracking-wider" style={{ color: "var(--muted)" }}>
                Live capture
              </span>
              <Badge tone={camOn ? "ok" : "neutral"}>{camOn ? "camera on" : "camera off"}</Badge>
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              <Button variant="ghost" onClick={capture} className="!px-2.5 !py-1.5 text-xs" disabled={!camOn}>
                <RefreshCw size={13} /> Freeze frame
              </Button>
              <label className="cursor-pointer">
                <input
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) void upload(file);
                    e.target.value = "";
                  }}
                />
                <span className="btn-ghost inline-flex items-center gap-2 rounded-xl border px-2.5 py-1.5 text-xs font-semibold" style={{ borderColor: "var(--border)" }}>
                  <Upload size={13} /> Upload
                </span>
              </label>
            </div>
          </div>
          <div className="relative aspect-video w-full bg-black">
            <video ref={videoRef} className="absolute inset-0 h-full w-full object-contain" playsInline muted />
            {!camOn ? (
              <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 text-center">
                <Camera size={32} style={{ color: "var(--muted)" }} />
                <div className="text-sm font-semibold" style={{ color: "#f5f5f4" }}>
                  Camera is off
                </div>
                <div className="max-w-sm text-xs" style={{ color: "var(--muted)" }}>
                  Start the camera, freeze a frame, then draw boxes on the captured image to classify each region.
                </div>
              </div>
            ) : null}
          </div>
        </Card>

        <DrawCanvas
          imageSrc={frozen?.src || null}
          regions={history.regions}
          onAdd={handleAdd}
          onRemove={history.remove}
          onClear={history.clear}
          onUndo={history.undo}
          onRedo={history.redo}
          canUndo={history.canUndo}
          canRedo={history.canRedo}
          onUpload={(file) => void upload(file)}
        />

        {result ? (
          <DetectionViewer
            imageUrl={frozen?.src || null}
            annotations={result.annotations}
            width={result.width}
            height={result.height}
            title="Realtime draw result"
          />
        ) : null}
      </div>

      <div className="flex flex-col gap-4">
        <Card className="p-4">
          <CardHeader
            icon={<Sparkles size={17} />}
            title="Capture & recognize"
            subtitle={`${history.regions.length} region(s) drawn`}
          />
          <div className="mt-3">
            <CategoryPanel value={category} onChange={(patch) => setCategory({ ...category, ...patch })} meta={meta} noun="Class" />
          </div>
          <div className="mt-4 flex flex-col gap-3 border-t pt-4" style={{ borderColor: "var(--border)" }}>
            <RangeField
              label="Confidence threshold"
              value={draw.confidence}
              min={0}
              max={100}
              onChange={(v) => setDraw({ ...draw, confidence: v })}
              suffix="%"
            />
            <RangeField
              label="Crop padding"
              value={draw.padding}
              min={0}
              max={50}
              onChange={(v) => setDraw({ ...draw, padding: v })}
              suffix="%"
            />
            <Field label="Request mode">
              <Select value={draw.request_mode} onChange={(e) => setDraw({ ...draw, request_mode: e.target.value as DrawSettings["request_mode"] })}>
                <option value="sequential">Sequential</option>
                <option value="parallel">Parallel</option>
                <option value="batched">Batched</option>
              </Select>
            </Field>
            <Toggle
              checked={autoRecognize}
              onChange={setAutoRecognize}
              label="Auto-recognize on draw"
              hint="Classify each new region immediately after it is drawn."
            />
            <div>
              <div className="label">Camera after freeze</div>
              <Segmented
                value={stopOnFreeze ? "stop" : "keep"}
                onChange={(v) => setStopOnFreeze(v === "stop")}
                options={[
                  { value: "keep", label: "Keep running" },
                  { value: "stop", label: "Stop camera" },
                ]}
              />
            </div>
          </div>
        </Card>

        {result ? (
          <Card className="p-4">
            <CardHeader icon={<ScanEye size={17} />} title="Class breakdown" subtitle={result.status} />
            <div className="mt-3 flex flex-col gap-1.5">
              {result.rows.map((row) => (
                <div key={row.index} className="flex items-center gap-2 rounded-lg border px-2.5 py-1.5" style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}>
                  <span className="text-[10px] font-bold" style={{ color: "var(--muted)" }}>
                    #{row.index}
                  </span>
                  <span className="truncate text-xs font-bold">{row.class}</span>
                  {row.is_new ? <Badge tone="accent">new</Badge> : null}
                  <span className="ml-auto text-[10px] font-bold" style={{ color: "var(--muted)" }}>
                    {row.confidence.toFixed(0)}%
                  </span>
                </div>
              ))}
            </div>
          </Card>
        ) : (
          <Card className="p-4">
            <EmptyState
              icon={<ScanEye size={22} />}
              title="Nothing captured yet"
              description="Freeze a camera frame (or upload an image), draw boxes, then recognize the regions."
            />
          </Card>
        )}
      </div>
      </div>
    </div>
  );
}
