import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Download,
  FolderOpen,
  LayoutGrid,
  Loader2,
  Play,
  Rows3,
  Search,
  Trash2,
  Upload,
} from "lucide-react";
import { classifyImages, listUploads, uploadImages } from "../lib/api";
import { exportClassificationCsv } from "../lib/exportCsv";
import type { ImageClassifyResult, UploadItem } from "../lib/types";
import { useApp } from "../state/AppContext";
import {
  Badge,
  Button,
  Card,
  CardHeader,
  EmptyState,
  Field,
  IconButton,
  Modal,
  PageHeader,
  ProgressBar,
  Segmented,
  Select,
  TextInput,
} from "../components/ui";
import { CategoryPanel, type CategoryValue } from "../components/CategoryPanel";
import { cx } from "../lib/format";

const PAGE_SIZE = 36;
type SortMode = "order" | "conf_asc" | "conf_desc";

function mergeUploads(prev: UploadItem[], incoming: UploadItem[]): UploadItem[] {
  const seen = new Set(prev.map((x) => x.id));
  return [...prev, ...incoming.filter((x) => !seen.has(x.id))];
}

function topConfidence(res?: ImageClassifyResult): number {
  if (!res || res.error || !res.predictions.length) return -1;
  return res.predictions[0].confidence;
}

function confidenceTone(conf: number): "ok" | "accent" | "warn" {
  if (conf >= 80) return "ok";
  if (conf >= 60) return "accent";
  return "warn";
}

function confidenceColor(conf: number): string {
  if (conf >= 80) return "var(--ok)";
  if (conf >= 60) return "var(--accent)";
  return "var(--warn)";
}

const ClassifyCard = memo(function ClassifyCard({
  img,
  res,
  compact,
  onRemove,
  onInspect,
}: {
  img: UploadItem;
  res?: ImageClassifyResult;
  compact: boolean;
  onRemove: (id: string) => void;
  onInspect: (img: UploadItem) => void;
}) {
  const top = res?.predictions?.[0];
  return (
    <div
      className="panel group flex flex-col overflow-hidden transition-shadow hover:shadow-md"
      style={{ borderColor: res?.error ? "var(--danger)" : "var(--border)" }}
    >
      <div
        role="button"
        tabIndex={0}
        onClick={() => onInspect(img)}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            onInspect(img);
          }
        }}
        className="relative cursor-pointer overflow-hidden"
        style={{ background: "var(--canvas-bg)" }}
      >
        <img
          src={img.thumb_url}
          alt={img.name}
          loading="lazy"
          decoding="async"
          className={cx(
            "w-full object-cover transition-transform duration-200 group-hover:scale-[1.02]",
            compact ? "aspect-square" : "aspect-[4/3]",
          )}
        />
        <button
          type="button"
          aria-label={`Remove ${img.name}`}
          title="Remove image"
          onClick={(e) => {
            e.stopPropagation();
            onRemove(img.id);
          }}
          className="absolute right-2 top-2 rounded-lg bg-black/60 p-1.5 text-white opacity-80 transition-opacity hover:bg-black/80 group-hover:opacity-100"
        >
          <Trash2 size={13} />
        </button>
        {top && !res?.error && (
          <span
            className="absolute bottom-2 left-2 rounded-md px-2 py-0.5 text-[11px] font-bold shadow-sm"
            style={{
              background: "rgba(8, 12, 10, 0.78)",
              color: "#fff",
            }}
          >
            {top.class} · {Math.round(top.confidence)}%
          </span>
        )}
      </div>

      <div className={cx("flex flex-1 flex-col gap-2", compact ? "p-2.5" : "p-3")}>
        <div className="flex items-center justify-between gap-2">
          <div
            className="min-w-0 truncate text-xs font-semibold"
            style={{ color: "var(--text)" }}
            title={img.name}
          >
            {img.name}
          </div>
          {!compact && img.width > 0 && img.height > 0 && (
            <span className="shrink-0 text-[10px] font-mono" style={{ color: "var(--muted)" }}>
              {img.width}×{img.height}
            </span>
          )}
        </div>

        {res?.error ? (
          <div className="line-clamp-2 text-xs" style={{ color: "var(--danger-fg)" }}>
            {res.error}
          </div>
        ) : res?.predictions?.length ? (
          <div className="flex flex-col gap-1.5">
            {res.predictions.slice(0, compact ? 1 : 3).map((p, i) => (
              <div key={`${p.class}-${i}`} className="flex flex-col gap-0.5">
                <div className="flex items-center justify-between gap-2 text-[11px]">
                  <span className="truncate font-semibold" style={{ color: "var(--text-soft)" }}>
                    {p.class}
                  </span>
                  <span
                    className="shrink-0 font-mono font-semibold"
                    style={{ color: confidenceColor(p.confidence) }}
                  >
                    {Math.round(p.confidence)}%
                  </span>
                </div>
                <ProgressBar percent={p.confidence} tone={confidenceColor(p.confidence)} />
              </div>
            ))}
            {res.predictions.length > (compact ? 1 : 3) && (
              <div className="text-[10.5px] font-semibold" style={{ color: "var(--muted)" }}>
                +{res.predictions.length - (compact ? 1 : 3)} more
              </div>
            )}
          </div>
        ) : (
          <div className="text-xs" style={{ color: "var(--muted)" }}>
            Ready to classify
          </div>
        )}
      </div>
    </div>
  );
});

export function ClassifyPage() {
  const { settings, meta, toast } = useApp();
  const isDecision = settings?.endpoint_mode === "decisions";
  const fileRef = useRef<HTMLInputElement | null>(null);
  const dragDepthRef = useRef(0);

  const [uploads, setUploads] = useState<UploadItem[]>([]);
  const [uploading, setUploading] = useState(false);
  const [dragActive, setDragActive] = useState(false);

  const [category, setCategory] = useState<CategoryValue>({
    strategy: isDecision ? "strict" : "hybrid",
    preset: "Custom / Blank",
    classes: "",
    definitions: "",
  });
  const [shape, setShape] = useState<"single" | "multi" | "top_k">("single");
  const [topK, setTopK] = useState(3);
  const [threshold, setThreshold] = useState(50);

  const [running, setRunning] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const [lastModel, setLastModel] = useState<string | null>(null);
  const [results, setResults] = useState<ImageClassifyResult[]>([]);
  const [filter, setFilter] = useState<"all" | "errors" | "low">("all");
  const [query, setQuery] = useState("");
  const [sort, setSort] = useState<SortMode>("order");
  const [density, setDensity] = useState<"comfortable" | "compact">("comfortable");
  const [visibleCount, setVisibleCount] = useState(PAGE_SIZE);
  const [inspected, setInspected] = useState<UploadItem | null>(null);

  useEffect(() => {
    setVisibleCount(PAGE_SIZE);
  }, [filter, query, sort]);

  useEffect(() => {
    if (isDecision && category.strategy === "free") {
      setCategory((prev) => ({ ...prev, strategy: "strict" }));
    }
  }, [isDecision, category.strategy]);

  const resultsById = useMemo(() => {
    const map = new Map<string, ImageClassifyResult>();
    for (const r of results) map.set(r.id, r);
    return map;
  }, [results]);

  const resultStats = useMemo(() => {
    let errors = 0;
    let low = 0;
    for (const r of results) {
      if (r.error) errors += 1;
      else if (r.predictions.some((p) => p.confidence < 60)) low += 1;
    }
    return { total: results.length, errors, low };
  }, [results]);

  const visibleUploads = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = uploads.filter((img) => {
      if (q && !img.name.toLowerCase().includes(q)) return false;
      const res = resultsById.get(img.id);
      if (filter === "errors") return Boolean(res?.error);
      if (filter === "low") {
        return Boolean(
          res && !res.error && res.predictions.some((p) => p.confidence < 60),
        );
      }
      return true;
    });
    if (sort === "order") return list;
    return list.slice().sort((a, b) => {
      const ca = topConfidence(resultsById.get(a.id));
      const cb = topConfidence(resultsById.get(b.id));
      return sort === "conf_asc" ? ca - cb : cb - ca;
    });
  }, [uploads, resultsById, filter, query, sort]);

  const handleRemove = useCallback((id: string) => {
    setUploads((prev) => prev.filter((x) => x.id !== id));
    setResults((prev) => prev.filter((r) => r.id !== id));
    setInspected((prev) => (prev?.id === id ? null : prev));
  }, []);

  const handleCategoryChange = useCallback((patch: Partial<CategoryValue>) => {
    setCategory((prev) => ({ ...prev, ...patch }));
  }, []);

  const handleInspect = useCallback((img: UploadItem) => {
    setInspected(img);
  }, []);

  async function onLoadExisting() {
    setUploading(true);
    try {
      const { items: existing } = await listUploads();
      setUploads((prev) => mergeUploads(prev, existing));
      toast(`Loaded ${existing.length} uploaded image(s).`, "success");
    } catch (err) {
      toast(err instanceof Error ? err.message : "Could not load uploads.", "error");
    } finally {
      setUploading(false);
    }
  }

  function exportJson() {
    const blob = new Blob([JSON.stringify(results, null, 2)], {
      type: "application/json;charset=utf-8;",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "classification_results.json";
    link.click();
    URL.revokeObjectURL(url);
  }

  async function onFiles(files: FileList | null) {
    if (!files || files.length === 0) return;
    setUploading(true);
    try {
      const added = await uploadImages(Array.from(files));
      setUploads((prev) => mergeUploads(prev, added));
    } catch (err) {
      toast(err instanceof Error ? err.message : "Upload failed.", "error");
    } finally {
      setUploading(false);
      if (fileRef.current) fileRef.current.value = "";
    }
  }

  async function onRun() {
    if (uploads.length === 0) {
      toast("Upload at least one image first.", "error");
      return;
    }
    const effectiveMode =
      isDecision && category.strategy === "free" ? "strict" : category.strategy;
    if (effectiveMode !== "free" && !category.classes.trim()) {
      toast("Enter at least one target class (comma-separated).", "error");
      return;
    }
    setRunning(true);
    setStatus("Running classification…");
    try {
      const res = await classifyImages({
        upload_ids: uploads.map((u) => u.id),
        classes: category.classes.trim(),
        definitions: category.definitions.trim(),
        class_mode: effectiveMode,
        classification_mode: shape,
        top_k: topK,
        multi_threshold: threshold,
      });
      setResults(res.results);
      setStatus(res.status);
      setLastModel(res.model || null);
      toast(res.status, "success");
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Classification failed.";
      setStatus(msg);
      toast(msg, "error");
    } finally {
      setRunning(false);
    }
  }

  const inspectedResult = inspected ? resultsById.get(inspected.id) : undefined;

  return (
    <div
      className="relative flex w-full flex-col gap-5"
      onDragEnter={(e) => {
        e.preventDefault();
        dragDepthRef.current += 1;
        setDragActive(true);
      }}
      onDragOver={(e) => {
        e.preventDefault();
      }}
      onDragLeave={() => {
        dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
        if (dragDepthRef.current === 0) setDragActive(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        dragDepthRef.current = 0;
        setDragActive(false);
        void onFiles(e.dataTransfer.files);
      }}
    >
      {dragActive && (
        <div
          className="animate-backdrop-in pointer-events-none fixed inset-0 z-40 flex items-center justify-center p-6"
          style={{
            background: "color-mix(in srgb, var(--bg) 72%, transparent)",
            backdropFilter: "blur(3px)",
          }}
        >
          <div
            className="rounded-2xl border-2 border-dashed px-10 py-8 text-center text-base font-bold shadow-lg"
            style={{
              borderColor: "var(--accent)",
              color: "var(--accent-fg)",
              background: "var(--surface)",
            }}
          >
            Drop images here to upload
          </div>
        </div>
      )}

      <PageHeader
        title="Image Classification"
        subtitle="Upload images and classify them with the active VLM or Decisions model."
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <input
              ref={fileRef}
              type="file"
              accept="image/*"
              multiple
              className="hidden"
              onChange={(e) => onFiles(e.target.files)}
            />
            <Button
              variant="ghost"
              onClick={() => fileRef.current?.click()}
              disabled={uploading}
            >
              {uploading ? <Loader2 size={14} className="animate-spin" /> : <Upload size={14} />}
              Upload
            </Button>
            <Button variant="ghost" onClick={onLoadExisting} disabled={uploading}>
              <FolderOpen size={14} />
              Load Uploads
            </Button>
            <Button
              variant="primary"
              onClick={onRun}
              disabled={running || uploads.length === 0}
            >
              {running ? <Loader2 size={14} className="animate-spin" /> : <Play size={14} />}
              Classify ({uploads.length})
            </Button>
          </div>
        }
      />

      <div className="grid items-start gap-5 xl:grid-cols-[300px_minmax(0,1fr)]">
        {/* Left sticky settings column */}
        <aside className="flex flex-col gap-4 xl:sticky xl:top-20">
          <Card>
            <CardHeader
              title="Settings"
              subtitle="Target classes & output shape."
            />
            <div className="flex flex-col gap-4">
              <CategoryPanel
                value={category}
                onChange={handleCategoryChange}
                meta={meta}
                noun="Classes"
              />
              <div className="divider" />
              <div className="flex flex-col gap-3">
                <div>
                  <div className="label">Output shape</div>
                  <Segmented
                    value={shape}
                    options={[
                      { value: "single", label: "Single" },
                      { value: "multi", label: "Multi" },
                      { value: "top_k", label: "Top-K" },
                    ]}
                    onChange={setShape}
                  />
                </div>
                {shape === "top_k" && (
                  <Field label="Top K">
                    <TextInput
                      type="number"
                      min={1}
                      max={20}
                      value={String(topK)}
                      onChange={(e) => setTopK(Math.max(1, Number(e.target.value) || 1))}
                    />
                  </Field>
                )}
                {shape === "multi" && (
                  <Field label="Threshold (%)">
                    <TextInput
                      type="number"
                      min={0}
                      max={100}
                      value={String(threshold)}
                      onChange={(e) =>
                        setThreshold(Math.max(0, Math.min(100, Number(e.target.value) || 0)))
                      }
                    />
                  </Field>
                )}
              </div>
              <div className="divider" />
              <div className="flex flex-wrap items-center gap-2">
                <Button
                  variant="ghost"
                  className="flex-1"
                  onClick={() => exportClassificationCsv(results, shape)}
                  disabled={results.length === 0}
                >
                  <Download size={14} />
                  CSV
                </Button>
                <Button
                  variant="ghost"
                  className="flex-1"
                  onClick={exportJson}
                  disabled={results.length === 0}
                >
                  <Download size={14} />
                  JSON
                </Button>
                {uploads.length > 0 && (
                  <Button
                    variant="ghost"
                    onClick={() => {
                      setUploads([]);
                      setResults([]);
                      setStatus(null);
                      setLastModel(null);
                      setQuery("");
                      setFilter("all");
                      setInspected(null);
                    }}
                    disabled={running}
                    aria-label="Clear all images"
                    title="Clear all images"
                  >
                    <Trash2 size={14} />
                  </Button>
                )}
              </div>
            </div>
          </Card>
        </aside>

        {/* Right workspace: status, filters, image grid */}
        <section className="flex min-w-0 flex-col gap-4">
          {status && (
            <div
              className="panel-flat flex flex-wrap items-center justify-between gap-2 px-4 py-3"
            >
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-semibold" style={{ color: "var(--text)" }}>
                  {status}
                </span>
                {lastModel && <Badge tone="neutral">{lastModel}</Badge>}
                {resultStats.total > 0 && (
                  <>
                    <Badge tone="ok">{resultStats.total} done</Badge>
                    {resultStats.low > 0 && (
                      <Badge tone="warn">{resultStats.low} low conf</Badge>
                    )}
                    {resultStats.errors > 0 && (
                      <Badge tone="danger">{resultStats.errors} errors</Badge>
                    )}
                  </>
                )}
              </div>
              {resultStats.total > 0 && (
                <Segmented
                  size="sm"
                  value={filter}
                  options={[
                    { value: "all", label: "All" },
                    { value: "low", label: `Low (${resultStats.low})` },
                    { value: "errors", label: `Errors (${resultStats.errors})` },
                  ]}
                  onChange={setFilter}
                />
              )}
            </div>
          )}

          {uploads.length > 0 && (
            <div
              className="flex flex-wrap items-center gap-2 rounded-xl border p-2"
              style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
            >
              <div className="relative min-w-[160px] flex-1">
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
              {resultStats.total > 0 && (
                <Select
                  aria-label="Sort results"
                  value={sort}
                  onChange={(e) => setSort(e.target.value as SortMode)}
                  className="!w-auto !py-1.5 !text-xs"
                >
                  <option value="order">Upload order</option>
                  <option value="conf_desc">Confidence ↓</option>
                  <option value="conf_asc">Confidence ↑</option>
                </Select>
              )}
              <IconButton
                active={density === "compact"}
                onClick={() => setDensity((d) => (d === "compact" ? "comfortable" : "compact"))}
                title={density === "compact" ? "Show larger cards" : "Show compact grid"}
                aria-label="Toggle grid density"
              >
                {density === "compact" ? <LayoutGrid size={14} /> : <Rows3 size={14} />}
              </IconButton>
              <span className="px-1 text-xs font-medium" style={{ color: "var(--muted)" }}>
                {visibleUploads.length} image{visibleUploads.length === 1 ? "" : "s"}
              </span>
            </div>
          )}

          {uploads.length === 0 ? (
            <button
              type="button"
              onClick={() => fileRef.current?.click()}
              className="w-full text-left"
            >
              <EmptyState
                icon={<Upload size={24} />}
                title="No images uploaded yet"
                description="Click here, use Upload above, or drag and drop files anywhere on this page."
              />
            </button>
          ) : visibleUploads.length === 0 ? (
            <EmptyState
              icon={<Search size={22} />}
              title="No images match the active filter"
              description="Clear the search box or switch back to All to see every uploaded image."
            />
          ) : (
            <>
              <div
                className={cx(
                  "grid gap-3",
                  density === "compact"
                    ? "grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 2xl:grid-cols-5"
                    : "grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 2xl:grid-cols-4",
                )}
              >
                {visibleUploads.slice(0, visibleCount).map((img) => (
                  <ClassifyCard
                    key={img.id}
                    img={img}
                    res={resultsById.get(img.id)}
                    compact={density === "compact"}
                    onRemove={handleRemove}
                    onInspect={handleInspect}
                  />
                ))}
              </div>
              {visibleUploads.length > visibleCount && (
                <div
                  className="flex flex-wrap items-center justify-between gap-2 text-xs"
                  style={{ color: "var(--muted)" }}
                >
                  <span>
                    Showing {visibleCount} of {visibleUploads.length} images
                  </span>
                  <div className="flex items-center gap-2">
                    <Button
                      variant="ghost"
                      className="!px-3 !py-1 !text-xs"
                      onClick={() => setVisibleCount((n) => n + PAGE_SIZE)}
                    >
                      Show {Math.min(PAGE_SIZE, visibleUploads.length - visibleCount)} more
                    </Button>
                    <Button
                      variant="ghost"
                      className="!px-3 !py-1 !text-xs"
                      onClick={() => setVisibleCount(visibleUploads.length)}
                    >
                      Show all
                    </Button>
                  </div>
                </div>
              )}
            </>
          )}
        </section>
      </div>

      <Modal
        open={Boolean(inspected)}
        onClose={() => setInspected(null)}
        title={inspected?.name || "Image"}
        wide
      >
        {inspected && (
          <div className="grid gap-5 md:grid-cols-[minmax(0,1fr)_300px]">
            <div
              className="flex items-center justify-center overflow-hidden rounded-xl border p-2"
              style={{ borderColor: "var(--border)", background: "var(--canvas-bg)" }}
            >
              <img
                src={inspected.url}
                alt={inspected.name}
                className="max-h-[65vh] w-auto rounded-lg object-contain"
              />
            </div>
            <div className="flex flex-col gap-4">
              <div className="flex flex-wrap items-center gap-2 text-xs" style={{ color: "var(--muted)" }}>
                {inspected.width > 0 && inspected.height > 0 && (
                  <Badge tone="neutral">
                    {inspected.width}×{inspected.height}
                  </Badge>
                )}
                {lastModel && <Badge tone="neutral">{lastModel}</Badge>}
              </div>

              {inspectedResult?.error ? (
                <div className="rounded-xl border p-3 text-sm" style={{ borderColor: "var(--danger)", color: "var(--danger-fg)" }}>
                  {inspectedResult.error}
                </div>
              ) : inspectedResult?.predictions?.length ? (
                <div className="flex flex-col gap-3">
                  <div className="label">Predictions</div>
                  {inspectedResult.predictions.map((p, i) => (
                    <div key={`${p.class}-${i}`} className="flex flex-col gap-1">
                      <div className="flex items-center justify-between gap-2 text-sm">
                        <span className="font-semibold" style={{ color: "var(--text)" }}>
                          {p.class}
                        </span>
                        <Badge tone={confidenceTone(p.confidence)}>
                          {Math.round(p.confidence)}%
                        </Badge>
                      </div>
                      <ProgressBar percent={p.confidence} tone={confidenceColor(p.confidence)} />
                    </div>
                  ))}
                </div>
              ) : (
                <div className="text-sm" style={{ color: "var(--muted)" }}>
                  Not classified yet. Click Classify to run the active model.
                </div>
              )}

              <div className="mt-auto flex justify-end border-t pt-3" style={{ borderColor: "var(--border)" }}>
                <Button
                  variant="ghost"
                  onClick={() => handleRemove(inspected.id)}
                >
                  <Trash2 size={14} />
                  Remove image
                </Button>
              </div>
            </div>
          </div>
        )}
      </Modal>
    </div>
  );
}
