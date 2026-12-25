import { useCallback, useEffect, useMemo, useRef, useState, type ReactElement, type ReactNode } from "react";
import {
  CheckCircle2,
  CircleDashed,
  Copy,
  FileDown,
  Image as ImageIcon,
  Layers,
  MoreHorizontal,
  Play,
  RefreshCw,
  ScanEye,
  Settings2,
  Square,
  XCircle,
} from "lucide-react";
import { useApp } from "../state/AppContext";
import {
  cancelBatch,
  deleteUpload,
  getImageDetail,
  getRun,
  listRuns,
  listUploads,
  startBatch,
  subscribeSse,
  uploadImages,
  withToken,
} from "../lib/api";
import type {
  BatchRun,
  CategoryStrategy,
  ImageDetail,
  PipelineSettings,
  Preprocessing,
  UploadItem,
} from "../lib/types";
import { CategoryPanel, type CategoryValue } from "../components/CategoryPanel";
import { ImageGallery } from "../components/ImageGallery";
import { PipelinePanel } from "../components/PipelinePanel";
import { PreprocessingPanel } from "../components/PreprocessingPanel";
import { DetectionViewer } from "../components/DetectionViewer";
import {
  Badge,
  Button,
  Card,
  CardHeader,
  Drawer,
  EmptyState,
  PageHeader,
  ProgressBar,
  Segmented,
  Select,
  Spinner,
  Toggle,
} from "../components/ui";
import { copyText, cx } from "../lib/format";

type StateTone = "queued" | "running" | "done" | "error" | "cancelled";

const STATE_META: Record<string, { label: string; tone: string; icon: ReactElement }> = {
  queued: { label: "Queued", tone: "neutral", icon: <CircleDashed size={13} /> },
  running: { label: "Processing", tone: "warn", icon: <RefreshCw size={13} className="animate-spin" /> },
  done: { label: "Done", tone: "ok", icon: <CheckCircle2 size={13} /> },
  error: { label: "Failed", tone: "danger", icon: <XCircle size={13} /> },
  cancelled: { label: "Cancelled", tone: "danger", icon: <Square size={13} /> },
  unknown: { label: "Unknown", tone: "neutral", icon: <CircleDashed size={13} /> },
};

function stateMeta(state?: string) {
  return STATE_META[state || "queued"] || STATE_META.unknown;
}

function OverflowMenu({
  items,
}: {
  items: { label: string; icon?: ReactNode; onClick: () => void; disabled?: boolean }[];
}) {
  const ref = useRef<HTMLDetailsElement>(null);
  return (
    <details ref={ref} className="relative">
      <summary
        className="flex h-8 w-8 cursor-pointer list-none items-center justify-center rounded-lg border transition-colors [&::-webkit-details-marker]:hidden hover:bg-[var(--surface-3)]"
        style={{ borderColor: "var(--border)", background: "var(--surface-2)", color: "var(--text)" }}
        aria-label="More actions"
        title="More actions"
      >
        <MoreHorizontal size={15} />
      </summary>
      <div
        className="absolute right-0 top-10 z-20 w-52 overflow-hidden rounded-xl border p-1 shadow-lg"
        style={{ borderColor: "var(--border)", background: "var(--surface)" }}
      >
        {items.map((item) => (
          <button
            key={item.label}
            type="button"
            disabled={item.disabled}
            onClick={() => {
              ref.current?.removeAttribute("open");
              item.onClick();
            }}
            className="flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-left text-xs font-semibold transition-colors hover:bg-[var(--surface-3)] disabled:cursor-not-allowed disabled:opacity-40"
            style={{ color: "var(--text)" }}
          >
            {item.icon}
            {item.label}
          </button>
        ))}
      </div>
    </details>
  );
}

export function BatchPage() {
  const { settings, meta, updateSettings, toast } = useApp();

  const [uploads, setUploads] = useState<UploadItem[]>([]);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [uploading, setUploading] = useState(false);

  const [category, setCategory] = useState<CategoryValue | null>(null);
  const [pipeline, setPipeline] = useState<PipelineSettings | null>(null);
  const [prep, setPrep] = useState<Preprocessing | null>(null);

  const [run, setRun] = useState<BatchRun | null>(null);
  const [history, setHistory] = useState<BatchRun[]>([]);
  const [starting, setStarting] = useState(false);

  const [activeStem, setActiveStem] = useState<string | null>(null);
  const [detail, setDetail] = useState<ImageDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [roundSel, setRoundSel] = useState<string>("best");
  const [detailOpen, setDetailOpen] = useState(false);
  const [showGrid, setShowGrid] = useState(true);

  const detailStemRef = useRef<string | null>(null);
  detailStemRef.current = activeStem;

  useEffect(() => {
    if (!settings) return;
    setCategory((prev) => prev || { ...settings.categories });
    setPipeline((prev) => prev || { ...settings.pipeline });
    setPrep((prev) => prev || { ...settings.preprocessing });
  }, [settings]);

  useEffect(() => {
    void listUploads()
      .then((res) => setUploads(res.items))
      .catch(() => undefined);
    void listRuns()
      .then((res) => setHistory(res.runs))
      .catch(() => undefined);
  }, []);

  const runId = run?.id;
  const runStatus = run?.status;

  useEffect(() => {
    if (!runId) return;
    let stop: (() => void) | null = null;
    stop = subscribeSse<BatchRun>(
      `/api/batch/runs/${runId}/events`,
      (snap) => {
        setRun((prev) => (prev && prev.id === snap.id ? snap : prev ? prev : snap));
        if (snap.status === "done" || snap.status === "error" || snap.status === "cancelled") {
          stop?.();
        }
      },
      () => undefined,
    );
    return () => stop?.();
  }, [runId]);

  // Refresh the open detail when its image finishes.
  useEffect(() => {
    if (!run || !activeStem) return;
    const info = run.images?.find((img) => img.stem === activeStem);
    if (info?.state === "done") {
      void loadDetail(run.id, activeStem, roundSel, false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [run?.done, run?.status]);

  useEffect(() => {
    if (runStatus === "done") {
      toast("Batch complete.", "success");
      void listRuns()
        .then((res) => setHistory(res.runs))
        .catch(() => undefined);
    } else if (runStatus === "error") {
      toast(run?.error || "Batch failed.", "error");
    } else if (runStatus === "cancelled") {
      toast("Batch cancelled.", "info");
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [runStatus]);

  const loadDetail = useCallback(
    async (id: string, stem: string, round: string, showDrawer: boolean) => {
      setDetailLoading(true);
      try {
        const result = await getImageDetail(id, stem, round);
        setDetail(result);
        if (showDrawer) setDetailOpen(true);
      } catch (err) {
        toast(err instanceof Error ? err.message : "Could not load image detail.", "error");
      } finally {
        setDetailLoading(false);
      }
    },
    [toast],
  );

  const openStem = (stem: string) => {
    setActiveStem(stem);
    setRoundSel("best");
    if (run) void loadDetail(run.id, stem, "best", true);
  };

  const changeRound = (round: string) => {
    setRoundSel(round);
    if (run && activeStem) void loadDetail(run.id, activeStem, round, true);
  };

  const selectedRoundInfo = useMemo(
    () => detail?.rounds.find((r) => r.round === detail.selected_round) ?? null,
    [detail],
  );

  const copyDetectionsJson = () => {
    if (!selectedRoundInfo) return;
    void copyText(JSON.stringify(selectedRoundInfo.detections || [], null, 2)).then((ok) =>
      toast(ok ? "Detections JSON copied." : "Copy blocked.", ok ? "success" : "error"),
    );
  };

  const copyRawOutput = () => {
    if (!selectedRoundInfo) return;
    void copyText(selectedRoundInfo.raw_text || "").then((ok) =>
      toast(ok ? "Raw output copied." : "Copy blocked.", ok ? "success" : "error"),
    );
  };

  const handleUpload = async (files: File[]) => {
    setUploading(true);
    try {
      const items = await uploadImages(files);
      setUploads((prev) => [...items, ...prev]);
      setSelected((prev) => {
        const next = new Set(prev);
        items.forEach((item) => next.add(item.id));
        return next;
      });
      toast(`Added ${items.length} image(s).`, "success");
    } catch (err) {
      toast(err instanceof Error ? err.message : "Upload failed.", "error");
    } finally {
      setUploading(false);
    }
  };

  const handleDelete = async (id: string) => {
    try {
      await deleteUpload(id);
      setUploads((prev) => prev.filter((item) => item.id !== id));
      setSelected((prev) => {
        const next = new Set(prev);
        next.delete(id);
        return next;
      });
    } catch (err) {
      toast(err instanceof Error ? err.message : "Could not delete image.", "error");
    }
  };

  const start = async () => {
    if (!category || !pipeline || !prep || !settings) return;
    if (!selected.size) {
      toast("Select at least one image.", "error");
      return;
    }
    setStarting(true);
    try {
      await updateSettings({
        categories: category,
        pipeline,
        preprocessing: prep,
      });
      const res = await startBatch({
        images: Array.from(selected),
        categories: category.classes,
        category_definitions: category.definitions,
        category_strategy: category.strategy as CategoryStrategy,
        max_rounds: pipeline.max_rounds,
        score_threshold: pipeline.score_threshold,
        detector_temp: pipeline.detector_temp,
        judge_temp: pipeline.judge_temp,
        concurrency: pipeline.concurrency,
        customize_prompts: settings.prompts.customize,
        detector_template: settings.prompts.detector_template,
        judge_template: settings.prompts.judge_template,
        write_yolo_labels: pipeline.write_yolo_labels,
        preprocessing: { ...prep, enabled: prep.enabled },
      });
      setRun(res.run);
      setDetail(null);
      setActiveStem(null);
    } catch (err) {
      toast(err instanceof Error ? err.message : "Could not start batch.", "error");
    } finally {
      setStarting(false);
    }
  };

  const cancel = async () => {
    if (!run) return;
    try {
      const res = await cancelBatch(run.id);
      toast(res.message, res.ok ? "info" : "error");
    } catch (err) {
      toast(err instanceof Error ? err.message : "Cancel failed.", "error");
    }
  };

  const selectHistoryRun = (id: string) => {
    if (!id || id === run?.id) return;
    setDetail(null);
    setDetailOpen(false);
    setActiveStem(null);
    void getRun(id)
      .then((full) => setRun(full))
      .catch((err) => toast(err instanceof Error ? err.message : "Could not load run.", "error"));
  };

  const active = run && (run.status === "queued" || run.status === "running");
  const progressPct = run && run.total ? Math.round((run.done / run.total) * 100) : 0;
  const stems = run?.stems || [];
  const registry = useMemo(() => {
    const map = new Map<string, { state: string; rounds_done: number; score: number | null }>();
    (run?.images || []).forEach((img) => map.set(img.stem, img));
    return map;
  }, [run]);
  const runOptions = useMemo(() => {
    const map = new Map<string, BatchRun>();
    history.forEach((item) => map.set(item.id, item));
    if (run) map.set(run.id, run);
    return Array.from(map.values());
  }, [history, run]);

  if (!settings || !meta || !category || !pipeline || !prep) {
    return (
      <div className="flex min-h-[40vh] items-center justify-center">
        <Spinner label="Loading batch workspace…" />
      </div>
    );
  }

  const maxImages = meta.limits.max_batch_images;

  const downloadZip = () => {
    if (!run) return;
    const url = withToken(`/api/batch/runs/${run.id}/download`);
    const a = document.createElement("a");
    a.href = url;
    a.download = `batch_${run.id}.zip`;
    document.body.appendChild(a);
    a.click();
    a.remove();
  };

  return (
    <div className="flex flex-col gap-5">
      <PageHeader
        icon={<Layers size={19} />}
        title="Batch Processing"
        subtitle={
          <span className="flex flex-wrap items-center gap-2">
            <span>
              {run
                ? `${run.message} · ${run.done}/${run.total} done${
                    run.failed ? ` · ${run.failed} failed` : ""
                  }${run.running ? ` · ${run.running} running` : ""}`
                : `${selected.size} image(s) selected · ${category.strategy} mode · ${uploads.length} in library`}
            </span>
            {run ? (
              <Badge
                tone={
                  run.status === "done"
                    ? "ok"
                    : run.status === "error" || run.status === "cancelled"
                      ? "danger"
                      : run.status === "running"
                        ? "warn"
                        : "neutral"
                }
              >
                {run.status}
              </Badge>
            ) : null}
          </span>
        }
        actions={
          active ? (
            <Button variant="danger" onClick={cancel}>
              <Square size={14} /> Stop
            </Button>
          ) : (
            <Button onClick={start} loading={starting} disabled={!selected.size}>
              <Play size={15} /> Start batch
            </Button>
          )
        }
      />

      {run ? (
        <Card className="p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="text-xs font-semibold" style={{ color: "var(--muted)" }}>
              {run.done} / {run.total} images
            </div>
            <span className="text-xs font-bold tabular-nums" style={{ color: "var(--text)" }}>
              {progressPct}%
            </span>
          </div>
          <div className="mt-2">
            <ProgressBar percent={progressPct} />
          </div>
          {run.logs ? (
            <details className="mt-3">
              <summary className="cursor-pointer text-[11px] font-semibold" style={{ color: "var(--muted)" }}>
                Run logs
              </summary>
              <pre className="code-block scroll-thin mt-2 max-h-40 whitespace-pre-wrap">{run.logs}</pre>
            </details>
          ) : null}
        </Card>
      ) : null}

      <div className="grid gap-5 xl:grid-cols-[minmax(360px,420px)_1fr]">
        {/* Left: inputs and settings */}
        <div className="flex flex-col gap-4">
          <Card className="p-4">
            <CardHeader
              icon={<ImageIcon size={17} />}
              title="Images"
              subtitle="Upload, then click thumbnails to select."
            />
            <div className="mt-3">
              <ImageGallery
                items={uploads}
                selected={selected}
                onToggle={(id) =>
                  setSelected((prev) => {
                    const next = new Set(prev);
                    if (next.has(id)) next.delete(id);
                    else next.add(id);
                    return next;
                  })
                }
                onClearSelection={() => setSelected(new Set())}
                onUpload={handleUpload}
                onDelete={handleDelete}
                uploading={uploading}
                maxImages={maxImages}
              />
            </div>
          </Card>

          <Card className="p-4">
            <CardHeader
              icon={<Settings2 size={17} />}
              title="Settings"
              subtitle="Categories, detector/judge loop, and preprocessing."
            />
            <div className="mt-4 flex flex-col gap-4">
              <section>
                <div className="label">Categories</div>
                <CategoryPanel value={category} onChange={(patch) => setCategory({ ...category, ...patch })} meta={meta} />
              </section>

              <section className="border-t pt-4" style={{ borderColor: "var(--border)" }}>
                <div className="label">Detector / judge loop</div>
                <PipelinePanel value={pipeline} onChange={(patch) => setPipeline({ ...pipeline, ...patch })} />
                <div className="mt-3 text-[11px]" style={{ color: "var(--muted)" }}>
                  Prompt overrides come from the{" "}
                  <a href="/prompts" className="font-semibold underline" style={{ color: "var(--accent)" }}>
                    Prompt Templates
                  </a>{" "}
                  tab ({settings.prompts.customize ? "custom prompts enabled" : "built-in prompts"}).
                </div>
              </section>

              <section className="border-t pt-4" style={{ borderColor: "var(--border)" }}>
                <div className="label">Preprocessing</div>
                <PreprocessingPanel value={prep} onChange={(patch) => setPrep({ ...prep, ...patch })} />
              </section>
            </div>
          </Card>
        </div>

        {/* Right: results */}
        <div className="flex flex-col gap-4">
          <Card className="flex min-h-[320px] flex-col p-4">
            <CardHeader
              icon={<Layers size={17} />}
              title="Results"
              subtitle={
                stems.length
                  ? `${stems.length} image(s) in this run`
                  : run
                    ? "Processing images…"
                    : "Run a batch to populate results."
              }
              actions={
                <div className="flex flex-wrap items-center justify-end gap-2">
                  {runOptions.length ? (
                    <Select
                      aria-label="Run history"
                      value={run?.id || ""}
                      onChange={(e) => selectHistoryRun(e.target.value)}
                      className="!w-auto max-w-[220px] !py-1.5 !text-xs"
                    >
                      {!run ? <option value="">Run history</option> : null}
                      {runOptions.map((item) => (
                        <option key={item.id} value={item.id}>
                          run_{item.id} · {item.total} img · {item.status}
                        </option>
                      ))}
                    </Select>
                  ) : null}
                  <Badge tone={stems.length ? "accent" : "neutral"}>{stems.length} results</Badge>
                  {run?.zip_available ? (
                    <Button variant="ghost" className="!px-2.5 !py-1.5 text-xs" onClick={downloadZip}>
                      <FileDown size={14} /> Download ZIP
                    </Button>
                  ) : null}
                </div>
              }
            />
            <div className="mt-3">
              {stems.length ? (
                <div className="scroll-thin grid max-h-[560px] grid-cols-2 gap-3 overflow-auto pr-1 sm:grid-cols-3">
                  {stems.map((stem) => {
                    const info = registry.get(stem);
                    const m = stateMeta(info?.state);
                    const src = run
                      ? withToken(`/api/batch/runs/${run.id}/images/${encodeURIComponent(stem)}/source`)
                      : "";
                    return (
                      <button
                        key={stem}
                        type="button"
                        onClick={() => openStem(stem)}
                        className={cx(
                          "group overflow-hidden rounded-xl border text-left transition-shadow hover:shadow-md",
                          activeStem === stem && "ring-2",
                        )}
                        style={{
                          borderColor: "var(--border)",
                          boxShadow:
                            activeStem === stem
                              ? "0 0 0 2px color-mix(in srgb, var(--accent) 40%, transparent)"
                              : undefined,
                        }}
                      >
                        <div className="relative">
                          <img src={src} alt={stem} className="h-32 w-full object-cover" loading="lazy" />
                          <div className="absolute left-1.5 top-1.5">
                            <Badge tone={m.tone as "ok" | "warn" | "danger" | "neutral"}>
                              {m.icon}
                              {m.label}
                            </Badge>
                          </div>
                        </div>
                        <div className="px-2 py-1.5">
                          <div className="truncate text-xs font-semibold" style={{ color: "var(--text)" }}>
                            {stem}
                          </div>
                          <div className="flex items-center justify-between text-[10px]" style={{ color: "var(--muted)" }}>
                            <span>{info?.rounds_done ? `round ${info.rounds_done}` : "—"}</span>
                            <span>{info?.score !== null && info?.score !== undefined ? `score ${info.score}/10` : ""}</span>
                          </div>
                        </div>
                      </button>
                    );
                  })}
                </div>
              ) : run ? (
                <div className="flex flex-col items-center gap-2 py-10">
                  <Spinner label="Waiting for the first results…" />
                </div>
              ) : (
                <EmptyState
                  icon={<Layers size={24} />}
                  title="No results yet"
                  description="Select images, tune the categories, then start a batch. Results appear here live over a streaming connection."
                />
              )}
            </div>
          </Card>
        </div>
      </div>

      <Drawer
        open={detailOpen && !!detail}
        onClose={() => setDetailOpen(false)}
        title={
          <span className="flex items-center gap-2">
            <ScanEye size={16} style={{ color: "var(--accent)" }} />
            <span className="truncate">{detail?.stem}</span>
          </span>
        }
        actions={
          detail ? (
            <OverflowMenu
              items={[
                {
                  label: "Copy detections JSON",
                  icon: <Copy size={13} />,
                  onClick: copyDetectionsJson,
                  disabled: !selectedRoundInfo,
                },
                {
                  label: "Copy raw output",
                  icon: <Copy size={13} />,
                  onClick: copyRawOutput,
                  disabled: !selectedRoundInfo?.raw_text,
                },
              ]}
            />
          ) : null
        }
        wide
      >
        {detailLoading || !detail ? (
          <div className="flex min-h-[240px] items-center justify-center">
            <Spinner label="Loading detection detail…" />
          </div>
        ) : (
          <div className="flex flex-col gap-4 lg:flex-row">
            <div className="min-w-0 flex-1">
              <DetectionViewer
                imageUrl={withToken(
                  `/api/batch/runs/${run?.id}/images/${encodeURIComponent(detail.stem)}/source?round=${roundSel}&grid=${showGrid ? "true" : "false"}`,
                )}
                annotations={detail.annotations}
                width={detail.width}
                height={detail.height}
                title="Annotated result"
              />
            </div>
            <div className="flex w-full flex-col gap-3 lg:w-[320px]">
              <div className="grid grid-cols-2 gap-2">
                <div className="panel-flat px-3 py-2">
                  <div className="label mb-0">Detections</div>
                  <div className="text-lg font-extrabold" style={{ color: "var(--text)" }}>
                    {detail.detections_count}
                  </div>
                </div>
                <div className="panel-flat px-3 py-2">
                  <div className="label mb-0">Size</div>
                  <div className="text-sm font-extrabold" style={{ color: "var(--text)" }}>
                    {detail.width}×{detail.height}
                  </div>
                </div>
              </div>

              <div>
                <div className="label">Round</div>
                <Segmented
                  value={roundSel}
                  onChange={changeRound}
                  options={[
                    { value: "best", label: "Best" },
                    ...detail.rounds.map((r) => ({
                      value: String(r.round),
                      label: `R${r.round} · ${r.score}`,
                    })),
                  ]}
                />
              </div>

              <div
                className="rounded-lg border px-3 py-2"
                style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
              >
                <Toggle
                  checked={showGrid}
                  onChange={setShowGrid}
                  label="Show coordinate grid"
                  hint="Overlay the preprocessing grid on the source image."
                />
              </div>

              <div className="scroll-thin flex max-h-[280px] flex-col gap-2 overflow-auto">
                {detail.rounds.map((r) => (
                  <div
                    key={r.round}
                    className="rounded-lg border px-3 py-2"
                    style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-bold" style={{ color: "var(--text)" }}>
                        Round {r.round}
                      </span>
                      <Badge tone={r.score >= 8 ? "ok" : r.score >= 5 ? "warn" : "danger"}>
                        {r.score}/10
                      </Badge>
                    </div>
                    <div className="mt-1 text-[11px]" style={{ color: "var(--muted)" }}>
                      {r.detections_count ?? 0} detection(s)
                    </div>
                    {r.feedback ? (
                      <div className="mt-1 line-clamp-4 text-[11px]" style={{ color: "var(--text-soft)" }}>
                        {r.feedback}
                      </div>
                    ) : null}
                  </div>
                ))}
                {detail.rounds.length === 0 ? (
                  <div className="text-xs" style={{ color: "var(--muted)" }}>
                    No round history recorded.
                  </div>
                ) : null}
              </div>

              {selectedRoundInfo ? (
                <details
                  className="rounded-lg border px-3 py-2"
                  style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
                >
                  <summary className="cursor-pointer text-xs font-bold" style={{ color: "var(--text)" }}>
                    Raw diagnostics · round {selectedRoundInfo.round}
                  </summary>
                  {selectedRoundInfo.parse_error ? (
                    <div
                      className="mt-2 rounded-md px-2 py-1.5 text-[11px]"
                      style={{ background: "color-mix(in srgb, var(--danger) 14%, transparent)", color: "var(--text)" }}
                    >
                      <div className="font-bold">Parse error</div>
                      <div className="break-words">{selectedRoundInfo.parse_error}</div>
                    </div>
                  ) : null}
                  <div className="label mt-2">Detector raw output</div>
                  <pre className="code-block scroll-thin mt-1 max-h-32 overflow-auto whitespace-pre-wrap text-[11px]">
                    {selectedRoundInfo.raw_text || "(no raw response recorded)"}
                  </pre>
                </details>
              ) : null}

              {selectedRoundInfo ? (
                <details
                  className="rounded-lg border px-3 py-2"
                  style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
                >
                  <summary className="cursor-pointer text-xs font-bold" style={{ color: "var(--text)" }}>
                    Detections JSON · round {selectedRoundInfo.round}
                  </summary>
                  <pre className="code-block scroll-thin mt-1 max-h-44 overflow-auto whitespace-pre-wrap text-[11px]">
                    {JSON.stringify(selectedRoundInfo.detections || [], null, 2)}
                  </pre>
                </details>
              ) : null}
            </div>
          </div>
        )}
      </Drawer>
    </div>
  );
}
