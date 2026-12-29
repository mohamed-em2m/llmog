import { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Camera,
  CameraOff,
  PenTool,
  Play,
  RefreshCw,
  RotateCw,
  ScanEye,
  Sparkles,
  Upload,
} from "lucide-react";
import { useApp } from "../state/AppContext";
import { classifyRegions } from "../lib/api";
import type {
  CategoryStrategy,
  ClassifyResult,
  DrawSettings,
} from "../lib/types";
import { CategoryPanel, type CategoryValue } from "../components/CategoryPanel";
import { ClassificationResults } from "../components/ClassificationResults";
import { DrawCanvas } from "../components/DrawCanvas";
import { useRegionHistory, type Region } from "../lib/useRegionHistory";
import {
  Alert,
  Badge,
  Button,
  Card,
  CardHeader,
  Collapsible,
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

function regionSignature(regions: Region[]): string {
  return regions
    .map(
      (r) =>
        `${r.id}:${r.kind || "box"}:${r.x1.toFixed(1)},${r.y1.toFixed(1)},${r.x2.toFixed(1)},${r.y2.toFixed(1)}`,
    )
    .join("|");
}

type ViewTab = "live" | "frozen" | "results";

const TAB_BASE =
  "-mb-px inline-flex items-center gap-1.5 whitespace-nowrap rounded-t-lg border-b-2 px-3.5 py-2 text-sm font-semibold transition-colors";

export function RealtimeDrawPage() {
  const { settings, meta, updateSettings, toast } = useApp();
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const captureRef = useRef<HTMLCanvasElement | null>(null);
  const requestSeqRef = useRef(0);

  const [camOn, setCamOn] = useState(false);
  const [frozen, setFrozen] = useState<{ src: string; live: boolean } | null>(null);
  const [frameSeq, setFrameSeq] = useState(0);
  const [category, setCategory] = useState<CategoryValue | null>(null);
  const [draw, setDraw] = useState<DrawSettings | null>(null);
  const [result, setResult] = useState<ClassifyResult | null>(null);
  const [resultSig, setResultSig] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [autoRecognize, setAutoRecognize] = useState(false);
  const [stopOnFreeze, setStopOnFreeze] = useState(false);
  const [viewTab, setViewTab] = useState<ViewTab>("live");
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
    setViewTab("live");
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
    requestSeqRef.current += 1;
    setBusy(false);
    setFrozen({ src, live: true });
    setFrameSeq((n) => n + 1);
    history.reset();
    setResult(null);
    setResultSig(null);
    setViewTab("frozen");
    if (stopOnFreezeRef.current) stopCamera();
  };

  const upload = async (file: File) => {
    try {
      const src = await fileToDataUrl(file);
      requestSeqRef.current += 1;
      setBusy(false);
      setFrozen({ src, live: false });
      setFrameSeq((n) => n + 1);
      history.reset();
      setResult(null);
      setResultSig(null);
      setViewTab("frozen");
    } catch (err) {
      toast(err instanceof Error ? err.message : "Could not read image.", "error");
    }
  };

  const currentSig = useMemo(
    () => (frozen ? `${frameSeq}:${regionSignature(history.regions)}` : ""),
    [frozen, frameSeq, history.regions],
  );
  const stale = !!result && currentSig !== resultSig && !busy;
  const regionCount = history.regions.length;

  const recognize = async (regions: Region[]) => {
    if (!frozen || !category || !draw) return;
    if (!regions.length) {
      toast("Draw at least one region.", "error");
      return;
    }
    const seq = ++requestSeqRef.current;
    const sig = `${frameSeq}:${regionSignature(regions)}`;
    setBusy(true);
    try {
      await updateSettings({
        draw: {
          ...draw,
          mode: category.strategy,
          preset: category.preset,
          classes: category.classes,
          definitions: category.definitions,
        },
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
      if (seq !== requestSeqRef.current) return;
      setResult(res);
      setResultSig(sig);
      if (!autoRecognize) setViewTab("results");
      toast("Recognition complete.", "success");
    } catch (err) {
      if (seq === requestSeqRef.current) {
        toast(err instanceof Error ? err.message : "Recognition failed.", "error");
      }
    } finally {
      if (seq === requestSeqRef.current) setBusy(false);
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

  const uploadInput = (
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
      <span
        className="btn-ghost inline-flex cursor-pointer items-center gap-1.5 rounded-xl border px-2.5 py-1.5 text-xs font-semibold"
        style={{ borderColor: "var(--border)" }}
      >
        <Upload size={13} /> Upload
      </span>
    </label>
  );

  return (
    <div className="flex flex-col gap-5">
      <PageHeader
        icon={<ScanEye size={19} />}
        title="Real-Time Draw"
        subtitle={`Live capture + region classification · ${regionCount} region(s) drawn${
          frozen ? (frozen.live ? " · frozen frame" : " · uploaded image") : " · no frame captured"
        }`}
        actions={
          <>
            <Button variant={camOn ? "ghost" : "primary"} onClick={camOn ? stopCamera : startCamera}>
              {camOn ? <CameraOff size={15} /> : <Camera size={15} />}
              {camOn ? "Stop camera" : "Start camera"}
            </Button>
            <Button
              onClick={() => void recognize(history.regions)}
              loading={busy}
              disabled={!regionCount || !frozen}
            >
              <Play size={15} /> Recognize
            </Button>
          </>
        }
      />

      <div className="grid gap-5 xl:grid-cols-[minmax(0,1.45fr)_minmax(320px,400px)]">
        <div className="flex min-w-0 flex-col gap-3">
          {stale ? (
            <Alert
              tone="warn"
              title="Regions changed since this result"
              action={
                regionCount ? (
                  <Button
                    variant="ghost"
                    className="!px-2 !py-1 text-xs"
                    onClick={() => void recognize(history.regions)}
                    loading={busy}
                  >
                    <RotateCw size={13} /> Re-run
                  </Button>
                ) : undefined
              }
            >
              The result below reflects an earlier set of regions — run recognition again to
              update it.
            </Alert>
          ) : null}

          <Card className="overflow-hidden">
            <div
              className="flex flex-wrap items-center justify-between gap-2 border-b px-3 pt-2"
              style={{ borderColor: "var(--border)" }}
            >
              <div role="tablist" className="flex items-center gap-1" aria-label="Capture workspace view">
                <button
                  type="button"
                  role="tab"
                  aria-selected={viewTab === "live"}
                  onClick={() => setViewTab("live")}
                  className={TAB_BASE}
                  style={{
                    borderBottomColor: viewTab === "live" ? "var(--accent)" : "transparent",
                    background: viewTab === "live" ? "var(--accent-soft)" : "transparent",
                    color: viewTab === "live" ? "var(--accent-fg)" : "var(--muted)",
                  }}
                >
                  <Camera size={14} /> Live
                  <Badge tone={camOn ? "ok" : "neutral"}>{camOn ? "on" : "off"}</Badge>
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={viewTab === "frozen"}
                  onClick={() => setViewTab("frozen")}
                  className={TAB_BASE}
                  style={{
                    borderBottomColor: viewTab === "frozen" ? "var(--accent)" : "transparent",
                    background: viewTab === "frozen" ? "var(--accent-soft)" : "transparent",
                    color: viewTab === "frozen" ? "var(--accent-fg)" : "var(--muted)",
                  }}
                >
                  <PenTool size={14} /> Frozen
                  <span
                    className="rounded-full px-1.5 py-0.5 text-[10px] font-bold tabular-nums"
                    style={{ background: "var(--surface-3)" }}
                  >
                    {regionCount}
                  </span>
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={viewTab === "results"}
                  onClick={() => setViewTab("results")}
                  className={TAB_BASE}
                  style={{
                    borderBottomColor: viewTab === "results" ? "var(--accent)" : "transparent",
                    background: viewTab === "results" ? "var(--accent-soft)" : "transparent",
                    color: viewTab === "results" ? "var(--accent-fg)" : "var(--muted)",
                  }}
                >
                  <Sparkles size={14} /> Results
                  {busy ? (
                    <Badge tone="warn">working</Badge>
                  ) : result ? (
                    <Badge tone={stale ? "warn" : "accent"}>
                      {result.rows.length} row{result.rows.length === 1 ? "" : "s"}
                    </Badge>
                  ) : null}
                </button>
              </div>
              <div className="flex items-center gap-1.5 pb-2">
                <Button
                  variant="ghost"
                  onClick={capture}
                  className="!px-2.5 !py-1.5 text-xs"
                  disabled={!camOn}
                  title={camOn ? "Freeze the current camera frame" : "Start the camera first"}
                >
                  <RefreshCw size={13} /> Freeze
                </Button>
                {uploadInput}
              </div>
            </div>

            {/* Live preview stays mounted so camera streams can attach before the tab is shown. */}
            <div
              className="relative aspect-video w-full bg-black"
              style={{ display: viewTab === "live" ? "block" : "none" }}
            >
              <video
                ref={videoRef}
                className="absolute inset-0 h-full w-full object-contain"
                playsInline
                muted
              />
              {!camOn ? (
                <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 px-4 text-center">
                  <Camera size={32} style={{ color: "var(--muted)" }} />
                  <div className="text-sm font-semibold" style={{ color: "#f5f5f4" }}>
                    Camera is off
                  </div>
                  <div className="max-w-sm text-xs" style={{ color: "var(--muted)" }}>
                    Start the camera and freeze a frame, or upload an image, then draw boxes to
                    classify each region.
                  </div>
                </div>
              ) : null}
            </div>

            <div className="animate-fade-in" style={{ display: viewTab === "frozen" ? "block" : "none" }}>
              {frozen ? (
                <DrawCanvas
                  imageSrc={frozen.src}
                  regions={history.regions}
                  onAdd={handleAdd}
                  onRemove={history.remove}
                  onClear={history.clear}
                  onUndo={history.undo}
                  onRedo={history.redo}
                  canUndo={history.canUndo}
                  canRedo={history.canRedo}
                  onUpload={(file) => void upload(file)}
                  height={520}
                  embedded
                />
              ) : (
                <EmptyState
                  icon={<Camera size={24} />}
                  title="No frozen frame yet"
                  description="Start the camera and click Freeze, or upload an image to draw regions on."
                  action={
                    <div className="flex flex-wrap items-center justify-center gap-2">
                      <Button
                        variant="primary"
                        onClick={() => setViewTab("live")}
                      >
                        <Camera size={14} /> Go live
                      </Button>
                      {uploadInput}
                    </div>
                  }
                />
              )}
            </div>

            <div className="animate-fade-in p-4" style={{ display: viewTab === "results" ? "block" : "none" }}>
              {result ? (
                <ClassificationResults
                  result={result}
                  confidence={draw.confidence}
                  title="Realtime draw results"
                  subtitle={stale ? "Stale — regions changed after this run" : result.status}
                />
              ) : busy ? (
                <div className="flex min-h-[320px] items-center justify-center">
                  <Spinner label="Recognizing regions…" />
                </div>
              ) : (
                <EmptyState
                  icon={<Sparkles size={24} />}
                  title="Nothing recognized yet"
                  description="Freeze a frame (or upload an image), draw regions, then click Recognize. Results include classes, confidence and YOLO labels."
                  action={
                    <Button variant="ghost" onClick={() => setViewTab(frozen ? "frozen" : "live")}>
                      {frozen ? (
                        <>
                          <PenTool size={14} /> Go to draw
                        </>
                      ) : (
                        <>
                          <Camera size={14} /> Back to live
                        </>
                      )}
                    </Button>
                  }
                />
              )}
            </div>
          </Card>
        </div>

        <div className="flex flex-col gap-4">
          <Card className="p-4">
            <CardHeader
              icon={<Sparkles size={17} />}
              title="Capture & recognize"
              subtitle={`${regionCount} region(s) drawn`}
            />
            <div className="mt-3">
              <CategoryPanel
                value={category}
                onChange={(patch) => setCategory({ ...category, ...patch })}
                meta={meta}
                noun="Class"
              />
            </div>
            <div
              className="mt-4 flex flex-col gap-3 border-t pt-4"
              style={{ borderColor: "var(--border)" }}
            >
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
              <Collapsible
                title="Crop & request options"
                subtitle={`${draw.confidence}% confidence · ${draw.padding}% pad · ${draw.request_mode}`}
              >
                <div className="flex flex-col gap-3">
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
                    <Select
                      value={draw.request_mode}
                      onChange={(e) =>
                        setDraw({
                          ...draw,
                          request_mode: e.target.value as DrawSettings["request_mode"],
                        })
                      }
                    >
                      <option value="sequential">Sequential</option>
                      <option value="parallel">Parallel</option>
                      <option value="batched">Batched</option>
                    </Select>
                  </Field>
                </div>
              </Collapsible>
            </div>
          </Card>

          <Card className="p-3">
            <div className="flex items-start gap-2 text-[11px]" style={{ color: "var(--muted)" }}>
              <AlertTriangle size={13} className="mt-0.5 shrink-0" />
              <span>
                Draw on the frozen frame: <span className="kbd">B</span> box ·{" "}
                <span className="kbd">O</span> ellipse · <span className="kbd">P</span> brush ·{" "}
                <span className="kbd">E</span> eraser · <span className="kbd">H</span> pan ·{" "}
                <span className="kbd">Space</span> hold to pan.
              </span>
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
}
