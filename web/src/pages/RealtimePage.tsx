import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Camera,
  CameraOff,
  CircleDot,
  Film,
  Loader2,
  MonitorPlay,
  Radio,
  RefreshCw,
  ScanEye,
  Square,
  Upload,
} from "lucide-react";
import { useApp } from "../state/AppContext";
import {
  getVideoJob,
  openRealtimeSocket,
  subscribeSse,
  uploadVideo,
  withToken,
} from "../lib/api";
import type { Annotation, CategoryStrategy, Preprocessing, RealtimeSettings, VideoJob } from "../lib/types";
import { CategoryPanel, type CategoryValue } from "../components/CategoryPanel";
import { DetectionViewer } from "../components/DetectionViewer";
import { PreprocessingPanel } from "../components/PreprocessingPanel";
import {
  Badge,
  Button,
  Card,
  CardHeader,
  Collapsible,
  Field,
  PageHeader,
  ProgressBar,
  RangeField,
  Select,
  Segmented,
  Spinner,
  Toggle,
} from "../components/ui";
import { cx } from "../lib/format";

const TRACKERS = [
  "CSRT (TrackerCSRT)",
  "KCF (TrackerKCF)",
  "MIL (TrackerMIL)",
  "BoT-SORT",
  "ByteTrack",
  "None (Pass-through)",
];

export function RealtimePage() {
  const { settings, meta, updateSettings, toast } = useApp();
  const videoRef = useRef<HTMLVideoElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const grabRef = useRef<HTMLCanvasElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const intervalRef = useRef<number | null>(null);
  const inFlightRef = useRef(false);
  const cfgRef = useRef<RealtimeSettings | null>(null);
  const categoryRef = useRef<CategoryValue | null>(null);
  const prepRef = useRef<Preprocessing | null>(null);

  const [category, setCategory] = useState<CategoryValue | null>(null);
  const [rt, setRt] = useState<RealtimeSettings | null>(null);
  const [prep, setPrep] = useState<Preprocessing | null>(null);
  const [camOn, setCamOn] = useState(false);
  const [connected, setConnected] = useState(false);
  const [annotations, setAnnotations] = useState<Annotation[]>([]);
  const [hud, setHud] = useState("");
  const [frameSize, setFrameSize] = useState({ w: 0, h: 0 });
  const [busyFrame, setBusyFrame] = useState(false);
  const [sameWindow, setSameWindow] = useState(true);

  // video mode
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [videoJob, setVideoJob] = useState<VideoJob | null>(null);
  const [videoBusy, setVideoBusy] = useState(false);

  useEffect(() => {
    if (!settings) return;
    setCategory((prev) => prev || {
      strategy: settings.realtime.mode,
      preset: settings.realtime.preset,
      classes: settings.realtime.classes,
      definitions: settings.realtime.definitions,
    });
    setRt((prev) => prev || { ...settings.realtime });
    setPrep((prev) => prev || { ...settings.preprocessing });
  }, [settings]);

  useEffect(() => {
    cfgRef.current = rt;
    categoryRef.current = category;
    prepRef.current = prep;
  }, [rt, category, prep]);

  const sendConfig = useCallback(() => {
    const ws = wsRef.current;
    const c = cfgRef.current;
    const cat = categoryRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN || !c || !cat) return;
    ws.send(
      JSON.stringify({
        type: "config",
        config: {
          categories: cat.classes,
          definitions: cat.definitions,
          strategy: cat.strategy,
          tracker: c.tracker,
          motion_gate: c.motion_gate,
          motion_sensitivity: c.motion_sensitivity,
          stale_refresh: c.stale_refresh,
          detector_temp: c.detector_temp,
          same_window: c.same_window,
          preprocessing: prepRef.current ? { ...prepRef.current } : { enabled: false },
        },
      }),
    );
  }, []);

  const drawOverlay = useCallback(
    (anns: Annotation[], size: { w: number; h: number }) => {
      const canvas = overlayRef.current;
      const video = videoRef.current;
      if (!canvas || !video) return;
      const rect = video.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const cw = rect.width;
      const ch = rect.height;
      canvas.width = Math.round(cw * dpr);
      canvas.height = Math.round(ch * dpr);
      canvas.style.width = `${cw}px`;
      canvas.style.height = `${ch}px`;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cw, ch);
      if (!size.w || !size.h) return;
      const scale = Math.min(cw / size.w, ch / size.h);
      const ox = (cw - size.w * scale) / 2;
      const oy = (ch - size.h * scale) / 2;
      const colors = ["#FF3B30", "#2196F3", "#34C759", "#FF9500", "#AF52DE", "#00C7BE"];
      ctx.lineWidth = 2;
      ctx.font = "12px Inter, sans-serif";
      ctx.textBaseline = "top";
      anns.forEach((ann, i) => {
        const color = ann.color || colors[i % colors.length];
        const x = ox + ann.bbox.x * scale;
        const y = oy + ann.bbox.y * scale;
        const w = ann.bbox.width * scale;
        const h = ann.bbox.height * scale;
        ctx.strokeStyle = color;
        ctx.strokeRect(x, y, w, h);
        const label = ann.score !== undefined ? `${ann.label} ${(ann.score * 100).toFixed(0)}%` : ann.label;
        const tw = ctx.measureText(label).width;
        ctx.fillStyle = color;
        ctx.fillRect(x, Math.max(0, y - 18), tw + 10, 18);
        ctx.fillStyle = "#fff";
        ctx.fillText(label, x + 5, Math.max(0, y - 18) + 3);
      });
    },
    [],
  );

  const stopCamera = useCallback(() => {
    if (intervalRef.current) {
      window.clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
    if (wsRef.current) {
      try {
        wsRef.current.close();
      } catch {
        /* ignore */
      }
      wsRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) videoRef.current.srcObject = null;
    setCamOn(false);
    setConnected(false);
    setAnnotations([]);
    setBusyFrame(false);
  }, []);

  useEffect(() => stopCamera, [stopCamera]);

  const grabFrame = (): Blob | null => {
    const video = videoRef.current;
    if (!video || !video.videoWidth) return null;
    const maxEdge = 1280;
    const scale = Math.min(1, maxEdge / Math.max(video.videoWidth, video.videoHeight));
    const w = Math.round(video.videoWidth * scale);
    const h = Math.round(video.videoHeight * scale);
    if (!grabRef.current) grabRef.current = document.createElement("canvas");
    const canvas = grabRef.current;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (!ctx) return null;
    ctx.drawImage(video, 0, 0, w, h);
    return dataUrlToBlob(canvas.toDataURL("image/jpeg", 0.85));
  };

  const decisionConfigError = (): string | null => {
    if (settings?.endpoint_mode !== "decisions" || !category) return null;
    if (category.strategy === "free") {
      return "Decision models require explicit categories in Strict or Hybrid mode; Free mode is not supported.";
    }
    if (!category.classes.trim()) {
      return "Decision models require at least one explicit category.";
    }
    return null;
  };

  const startCamera = async () => {
    if (!rt || !category) return;
    const decisionError = decisionConfigError();
    if (decisionError) {
      toast(decisionError, "error");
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

      const ws = openRealtimeSocket();
      wsRef.current = ws;
      ws.binaryType = "arraybuffer";
      ws.onopen = () => {
        setConnected(true);
        sendConfig();
      };
      ws.onmessage = (event) => {
        inFlightRef.current = false;
        setBusyFrame(false);
        try {
          const data = JSON.parse(event.data);
          if (data.type === "result") {
            const size = { w: data.frame_w || 0, h: data.frame_h || 0 };
            setFrameSize(size);
            setAnnotations(data.annotations || []);
            setHud(data.hud || "");
            drawOverlay(data.annotations || [], size);
          } else if (data.type === "error") {
            toast(data.detail || "Realtime frame failed.", "error");
          }
        } catch {
          /* ignore */
        }
      };
      ws.onclose = () => {
        setConnected(false);
        inFlightRef.current = false;
      };

      if (intervalRef.current) window.clearInterval(intervalRef.current);
      intervalRef.current = window.setInterval(() => {
        const sock = wsRef.current;
        if (!sock || sock.readyState !== WebSocket.OPEN || inFlightRef.current) return;
        const blob = grabFrame();
        if (!blob) return;
        inFlightRef.current = true;
        setBusyFrame(true);
        void blob.arrayBuffer().then((buf) => sock.send(buf));
      }, 700);
    } catch (err) {
      toast(err instanceof Error ? err.message : "Camera access failed.", "error");
      stopCamera();
    }
  };

  const toggleCamera = async () => {
    if (camOn) stopCamera();
    else await startCamera();
  };

  const applyConfig = async () => {
    if (!rt || !category) return;
    await updateSettings({
      realtime: {
        ...rt,
        mode: category.strategy,
        preset: category.preset,
        classes: category.classes,
        definitions: category.definitions,
      },
      ...(prep ? { preprocessing: prep } : {}),
    });
    sendConfig();
    toast("Realtime configuration applied.", "success");
  };

  const startVideo = async () => {
    if (!videoFile || !category || !rt) return;
    const decisionError = decisionConfigError();
    if (decisionError) {
      toast(decisionError, "error");
      return;
    }
    setVideoBusy(true);
    setVideoJob(null);
    try {
      const job = await uploadVideo(videoFile, {
        sampling_interval: rt.sample_interval,
        categories: category.classes,
        definitions: category.definitions,
        strategy: category.strategy,
        tracker: rt.tracker,
        detector_temp: rt.detector_temp,
        preprocessing: prep ? { ...prep } : { enabled: false },
      });
      setVideoJob(job);
      const stop = subscribeSse<VideoJob>(
        `/api/realtime/video/${job.id}/events`,
        (snap) => {
          setVideoJob(snap);
          if (snap.status === "done") {
            toast(snap.message || "Video processed.", "success");
            stop();
          } else if (snap.status === "error") {
            toast(snap.error || "Video processing failed.", "error");
            stop();
          }
        },
        () => undefined,
      );
    } catch (err) {
      toast(err instanceof Error ? err.message : "Video upload failed.", "error");
    } finally {
      setVideoBusy(false);
    }
  };

  if (!settings || !meta || !category || !rt || !prep) {
    return (
      <div className="flex min-h-[40vh] items-center justify-center">
        <Spinner label="Loading realtime workspace…" />
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-5">
      <PageHeader
        icon={<MonitorPlay size={19} />}
        title="Real-Time Detection"
        subtitle={
          camOn
            ? `${connected ? "Streaming" : "Connecting"} · ${annotations.length} box(es) · ${rt.tracker}`
            : "Webcam stream with live tracking plus video file analysis"
        }
        actions={
          <>
            <Button
              variant={camOn ? "danger" : "primary"}
              onClick={toggleCamera}
            >
              {camOn ? <CameraOff size={15} /> : <Camera size={15} />}
              {camOn ? "Stop camera" : "Start camera"}
            </Button>
            <Button variant="ghost" onClick={() => void applyConfig()}>
              <RefreshCw size={14} /> Save & apply
            </Button>
          </>
        }
      />

      <div className="grid gap-5 xl:grid-cols-[minmax(0,1.45fr)_minmax(320px,420px)]">
      <div className="flex flex-col gap-4">
        <Card className="overflow-hidden">
          <div
            className="flex flex-wrap items-center justify-between gap-2 border-b px-3 py-2"
            style={{ borderColor: "var(--border)" }}
          >
            <div className="flex items-center gap-2">
              <Radio size={15} style={{ color: connected ? "var(--ok)" : "var(--muted)" }} />
              <span className="text-xs font-bold uppercase tracking-wider" style={{ color: "var(--muted)" }}>
                Webcam
              </span>
              <Badge tone={connected ? "ok" : camOn ? "warn" : "neutral"}>
                {connected ? "streaming" : camOn ? "connecting" : "offline"}
              </Badge>
              {busyFrame ? <Loader2 size={13} className="animate-spin" style={{ color: "var(--accent)" }} /> : null}
            </div>
            <div className="text-[11px] font-semibold" style={{ color: "var(--muted)" }}>
              Camera controls are in the page header
            </div>
          </div>
          <div className="relative aspect-video w-full bg-black">
            <video
              ref={videoRef}
              className="absolute inset-0 h-full w-full object-contain"
              playsInline
              muted
            />
            <canvas ref={overlayRef} className="absolute inset-0 h-full w-full" />
            {!camOn ? (
              <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 text-center">
                <Camera size={34} style={{ color: "var(--muted)" }} />
                <div className="text-sm font-semibold" style={{ color: "#f5f5f4" }}>
                  Camera is off
                </div>
                <div className="max-w-sm text-xs" style={{ color: "var(--muted)" }}>
                  Start the camera to stream frames to the backend. Detections return over a WebSocket and are drawn
                  here.
                </div>
              </div>
            ) : null}
            {sameWindow && annotations.length ? (
              <div className="pointer-events-none absolute left-2 top-2 flex flex-col gap-1">
                {annotations.slice(0, 6).map((ann, i) => (
                  <span
                    key={`${ann.label}-${i}`}
                    className="rounded px-1.5 py-0.5 text-[10px] font-bold"
                    style={{ background: "rgba(10,8,6,0.75)", color: ann.color || "#f5f5f4" }}
                  >
                    {ann.label}
                    {ann.score !== undefined ? ` ${(ann.score * 100).toFixed(0)}%` : ""}
                  </span>
                ))}
              </div>
            ) : null}
            <div className="pointer-events-none absolute bottom-2 left-2 flex items-center gap-2">
              <span className="chip">
                <CircleDot size={11} /> {annotations.length} boxes
              </span>
              {frameSize.w ? (
                <span className="chip">
                  {frameSize.w}×{frameSize.h}
                </span>
              ) : null}
            </div>
          </div>
          {hud ? (
            <div
              className="border-t px-3 py-2 text-[11px]"
              style={{ borderColor: "var(--border)", color: "var(--muted)" }}
              dangerouslySetInnerHTML={{ __html: hud }}
            />
          ) : null}
        </Card>

        <Card className="p-4">
          <CardHeader
            icon={<Film size={17} />}
            title="Video analysis"
            subtitle="Sample frames from a video file, run detection, and review the results."
          />
          <div className="mt-3 flex flex-col gap-3">
            <div className="flex flex-wrap items-center gap-2">
              <label className="cursor-pointer">
                <input
                  type="file"
                  accept="video/*"
                  className="hidden"
                  onChange={(e) => {
                    setVideoFile(e.target.files?.[0] || null);
                    e.target.value = "";
                  }}
                />
                <span className="btn-ghost inline-flex items-center gap-2 rounded-xl border px-3 py-2 text-sm font-semibold" style={{ borderColor: "var(--border)" }}>
                  <Upload size={14} /> {videoFile ? videoFile.name : "Choose video"}
                </span>
              </label>
              <Button onClick={startVideo} loading={videoBusy} disabled={!videoFile}>
                <MonitorPlay size={15} /> Process video
              </Button>
              {videoJob ? <Badge tone={videoJob.status === "done" ? "ok" : videoJob.status === "error" ? "danger" : "warn"}>{videoJob.status}</Badge> : null}
            </div>
            {videoJob ? (
              <div className="flex flex-col gap-2">
                <ProgressBar percent={Math.round((videoJob.progress || 0) * 100)} />
                <div className="text-xs" style={{ color: "var(--muted)" }}>
                  {videoJob.message} · {videoJob.frame_count} frame(s)
                </div>
              </div>
            ) : null}
            {videoJob?.frames?.length ? (
              <div className="scroll-thin grid max-h-[280px] grid-cols-3 gap-2 overflow-auto pr-1 sm:grid-cols-4">
                {videoJob.frames.map((src, i) => (
                  <a
                    key={src}
                    href={withToken(src)}
                    target="_blank"
                    rel="noreferrer"
                    className="overflow-hidden rounded-lg border"
                    style={{ borderColor: "var(--border)" }}
                  >
                    <img src={withToken(src)} alt={`frame ${i}`} className="h-20 w-full object-cover" loading="lazy" />
                  </a>
                ))}
              </div>
            ) : null}
            {videoJob?.last_image ? (
              <DetectionViewer
                imageUrl={withToken(videoJob.last_image)}
                annotations={videoJob.last_annotations || []}
                title="Last sampled frame"
                compact
              />
            ) : null}
          </div>
        </Card>
      </div>

      <div className="flex flex-col gap-4">
        <Card className="p-4">
          <CardHeader
            icon={<ScanEye size={17} />}
            title="Realtime configuration"
            subtitle="Applied live to the stream socket."
          />
          <div className="mt-3">
            <CategoryPanel
              value={category}
              onChange={(patch) => setCategory({ ...category, ...patch })}
              meta={meta}
              noun="Category"
            />
          </div>
          <div className="mt-4 flex flex-col gap-3 border-t pt-4" style={{ borderColor: "var(--border)" }}>
            <Field label="Tracker">
              <Select value={rt.tracker} onChange={(e) => setRt({ ...rt, tracker: e.target.value })}>
                {(meta.tracker_algorithms?.length ? meta.tracker_algorithms : TRACKERS).map((t) => (
                  <option key={t} value={t}>
                    {t}
                  </option>
                ))}
              </Select>
            </Field>
            <RangeField
              label="Detector temperature"
              value={rt.detector_temp}
              min={0}
              max={1.5}
              step={0.05}
              onChange={(v) => setRt({ ...rt, detector_temp: v })}
            />
            <Toggle
              checked={rt.same_window}
              onChange={(v) => setRt({ ...rt, same_window: v })}
              label="Same-window overlay"
              hint="Draw detections directly over the live video."
            />
            <Toggle
              checked={sameWindow}
              onChange={setSameWindow}
              label="Show inline labels"
              hint="Overlay the top labels on the video preview."
            />
          </div>
        </Card>

        <Card className="p-4">
          <CardHeader icon={<ActivityIcon />} title="Motion gate & tracking" subtitle="Reduce redundant model calls on static frames." />
          <div className="mt-3 flex flex-col gap-3">
            <Toggle
              checked={rt.motion_gate}
              onChange={(v) => setRt({ ...rt, motion_gate: v })}
              label="Motion gate"
              hint="Skip frames that barely change."
            />
            <RangeField
              label="Motion sensitivity"
              value={rt.motion_sensitivity}
              min={0}
              max={10}
              step={0.1}
              onChange={(v) => setRt({ ...rt, motion_sensitivity: v })}
              suffix="%"
            />
            <RangeField
              label="Stale refresh"
              value={rt.stale_refresh}
              min={0}
              max={15}
              step={0.5}
              onChange={(v) => setRt({ ...rt, stale_refresh: v })}
              suffix="s"
            />
            <RangeField
              label="Video sampling interval"
              value={rt.sample_interval}
              min={0.2}
              max={10}
              step={0.1}
              onChange={(v) => setRt({ ...rt, sample_interval: v })}
              suffix="s"
            />
          </div>
        </Card>

        {prep ? (
          <Card className="p-4">
            <CardHeader icon={<Radio size={17} />} title="Preprocessing" subtitle="Applied to every streamed frame (resize, contrast, SoM, tiling)." />
            <div className="mt-3">
              <PreprocessingPanel value={prep} onChange={(patch) => setPrep({ ...prep, ...patch })} />
            </div>
          </Card>
        ) : null}
      </div>
      </div>
    </div>
  );
}

function ActivityIcon() {
  return <Radio size={17} />;
}

function dataUrlToBlob(dataUrl: string): Blob {
  const [meta, b64] = dataUrl.split(",");
  const mime = /data:(.*?);base64/.exec(meta)?.[1] || "image/jpeg";
  const binary = atob(b64);
  const len = binary.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i += 1) bytes[i] = binary.charCodeAt(i);
  return new Blob([bytes], { type: mime });
}
