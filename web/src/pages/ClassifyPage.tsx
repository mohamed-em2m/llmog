import { useRef, useState } from "react";
import { Download, FolderOpen, Loader2, Play, Trash2, Upload } from "lucide-react";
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
  Segmented,
  TextInput,
  Textarea,
} from "../components/ui";

export function ClassifyPage() {
  const { settings, toast } = useApp();
  const isDecision = settings?.endpoint_mode === "decisions";
  const fileRef = useRef<HTMLInputElement | null>(null);

  const [uploads, setUploads] = useState<UploadItem[]>([]);
  const [uploading, setUploading] = useState(false);
  const [dragActive, setDragActive] = useState(false);

  const [classes, setClasses] = useState("");
  const [definitions, setDefinitions] = useState("");
  const [classMode, setClassMode] = useState<"strict" | "hybrid" | "free">(
    isDecision ? "strict" : "hybrid",
  );
  const [shape, setShape] = useState<"single" | "multi" | "top_k">("single");
  const [topK, setTopK] = useState(3);
  const [threshold, setThreshold] = useState(50);

  const [running, setRunning] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const [results, setResults] = useState<ImageClassifyResult[]>([]);
  const [filter, setFilter] = useState<"all" | "errors" | "low">("all");

  async function onLoadExisting() {
    setUploading(true);
    try {
      const { items: existing } = await listUploads();
      setUploads((prev) => {
        const seen = new Set(prev.map((x) => x.id));
        return [...prev, ...existing.filter((x) => !seen.has(x.id))];
      });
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
      setUploads((prev) => {
        const seen = new Set(prev.map((x) => x.id));
        return [...prev, ...added.filter((x) => !seen.has(x.id))];
      });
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
    const effectiveMode = isDecision && classMode === "free" ? "strict" : classMode;
    if (effectiveMode !== "free" && !classes.trim()) {
      toast("Enter at least one target class (comma-separated).", "error");
      return;
    }
    setRunning(true);
    setStatus("Running classification…");
    try {
      const res = await classifyImages({
        upload_ids: uploads.map((u) => u.id),
        classes: classes.trim(),
        definitions: definitions.trim(),
        class_mode: effectiveMode,
        classification_mode: shape,
        top_k: topK,
        multi_threshold: threshold,
      });
      setResults(res.results);
      setStatus(res.status);
      toast(res.status, "success");
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Classification failed.";
      setStatus(msg);
      toast(msg, "error");
    } finally {
      setRunning(false);
    }
  }

  return (
    <div
      className="mx-auto flex w-full max-w-6xl flex-col gap-4"
      onDragOver={(e) => {
        e.preventDefault();
        setDragActive(true);
      }}
      onDragLeave={() => setDragActive(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragActive(false);
        void onFiles(e.dataTransfer.files);
      }}
    >
      {dragActive && (
        <div
          className="rounded-xl border-2 border-dashed p-6 text-center text-sm font-semibold"
          style={{ borderColor: "var(--accent)", color: "var(--accent)", background: "var(--surface-2)" }}
        >
          Drop images here to upload
        </div>
      )}
      <Card>
        <CardHeader
          title="Image Classification"
          subtitle="Upload one or more images and classify them using the active VLM or Decisions model."
          actions={
            <div className="flex items-center gap-2">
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
                Upload Images
              </Button>
              <Button
                variant="ghost"
                onClick={onLoadExisting}
                disabled={uploading}
              >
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
              <Button
                variant="ghost"
                onClick={() => exportClassificationCsv(results, shape)}
                disabled={results.length === 0}
              >
                <Download size={14} />
                CSV
              </Button>
              <Button
                variant="ghost"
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
                  }}
                  disabled={running}
                >
                  <Trash2 size={14} />
                  Clear
                </Button>
              )}
            </div>
          }
        />

        <div className="grid gap-4 md:grid-cols-2">
          <div className="flex flex-col gap-3">
            <Field label="Target classes (comma-separated)">
              <TextInput
                value={classes}
                onChange={(e) => setClasses(e.target.value)}
                placeholder="scratch, dent, crack, ok"
              />
            </Field>
            <Field label="Class definitions (optional)">
              <Textarea
                rows={3}
                value={definitions}
                onChange={(e) => setDefinitions(e.target.value)}
                placeholder="- scratch: thin surface mark"
              />
            </Field>
          </div>
          <div className="flex flex-col gap-3">
            <div>
              <div className="label">Class mode</div>
              <Segmented
                value={isDecision && classMode === "free" ? "strict" : classMode}
                options={[
                  { value: "strict", label: "Strict" },
                  { value: "hybrid", label: "Hybrid" },
                  ...(isDecision ? [] : [{ value: "free" as const, label: "Free" }]),
                ]}
                onChange={setClassMode}
              />
              {isDecision && (
                <div className="hint">
                  Decision models are closed-set only (Strict/Hybrid).
                </div>
              )}
            </div>
            <div>
              <div className="label">Classification shape</div>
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
        </div>

        {status && (
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
            <div className="text-xs font-semibold" style={{ color: "var(--text)" }}>
              {status}
            </div>
            {results.length > 0 && (
              <Segmented
                value={filter}
                options={[
                  { value: "all", label: "All" },
                  { value: "low", label: "Low conf" },
                  { value: "errors", label: "Errors" },
                ]}
                onChange={setFilter}
              />
            )}
          </div>
        )}
      </Card>

      {uploads.length === 0 ? (
        <EmptyState
          title="No images uploaded yet"
          description="Upload one or more images above to run whole-image classification."
        />
      ) : (
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {uploads
            .filter((img) => {
              const res = results.find((r) => r.id === img.id);
              if (filter === "errors") return Boolean(res?.error);
              if (filter === "low") {
                return Boolean(
                  res &&
                    !res.error &&
                    res.predictions.some((p) => p.confidence < 60),
                );
              }
              return true;
            })
            .map((img) => {
            const res = results.find((r) => r.id === img.id);
            return (
              <Card key={img.id} className="flex flex-col gap-2">
                <div className="relative overflow-hidden rounded-lg bg-black/20">
                  <img
                    src={img.thumb_url}
                    alt={img.name}
                    className="h-44 w-full object-cover"
                  />
                  <button
                    type="button"
                    aria-label={`Remove ${img.name}`}
                    onClick={() => {
                      setUploads((prev) => prev.filter((x) => x.id !== img.id));
                      setResults((prev) => prev.filter((r) => r.id !== img.id));
                    }}
                    className="absolute right-2 top-2 rounded-md bg-black/60 p-1.5 text-white hover:bg-black/80"
                  >
                    <Trash2 size={13} />
                  </button>
                </div>
                <div className="truncate text-xs font-semibold" style={{ color: "var(--text)" }}>
                  {img.name}
                </div>
                {res?.error ? (
                  <div className="text-xs text-red-400">{res.error}</div>
                ) : res?.predictions?.length ? (
                  <div className="flex flex-wrap gap-1.5">
                    {res.predictions.map((p, i) => (
                      <Badge key={`${p.class}-${i}`} tone="accent">
                        {p.class} · {Math.round(p.confidence)}%
                      </Badge>
                    ))}
                  </div>
                ) : (
                  <div className="text-xs" style={{ color: "var(--muted)" }}>
                    Ready to classify
                  </div>
                )}
              </Card>
            );
          })}
        </div>
      )}
    </div>
  );
}
