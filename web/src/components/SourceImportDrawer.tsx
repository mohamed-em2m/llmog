import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type FormEvent,
} from "react";
import {
  AlertCircle,
  ChevronDown,
  FolderOpen,
  Info,
  Link2,
  Loader2,
  Sparkles,
  UploadCloud,
} from "lucide-react";
import type {
  DatasetProvider,
  DatasetProvidersMeta,
  ManagedDataset,
} from "../lib/types";
import {
  importImageDataset,
  importYoloDataset,
  uploadImageDataset,
  uploadYoloDataset,
} from "../lib/api";
import { cx } from "../lib/format";
import { Badge, Button, Drawer, Select, TextInput, Toggle } from "./ui";

type SourceType = "folder" | "link" | "upload";

const IMAGE_PROVIDERS: { value: DatasetProvider; label: string }[] = [
  { value: "auto", label: "Auto-detect" },
  { value: "kaggle", label: "Kaggle" },
  { value: "huggingface", label: "Hugging Face" },
  { value: "roboflow", label: "Roboflow" },
  { value: "url", label: "Direct URL" },
];

const PROVIDER_LABELS: Record<string, string> = {
  auto: "Auto",
  path: "Server folder",
  url: "Direct URL",
  kaggle: "Kaggle",
  huggingface: "Hugging Face",
  roboflow: "Roboflow",
  archive: "Archive upload",
};

function detectImageProvider(source: string): DatasetProvider {
  const lower = source.trim().toLowerCase();
  if (lower.startsWith("kaggle:") || lower.includes("kaggle.com/datasets/")) {
    return "kaggle";
  }
  if (lower.startsWith("hf://") || lower.includes("huggingface.co/datasets/")) {
    return "huggingface";
  }
  if (
    lower.startsWith("roboflow://") ||
    lower.includes("universe.roboflow.com/")
  ) {
    return "roboflow";
  }
  return "url";
}

function isCredentialProvider(provider: DatasetProvider): boolean {
  return (
    provider === "kaggle" ||
    provider === "huggingface" ||
    provider === "roboflow"
  );
}

function elapsedLabel(seconds: number): string {
  const mins = Math.floor(seconds / 60);
  return `${mins}:${String(seconds % 60).padStart(2, "0")}`;
}

export function SourceImportDrawer({
  open,
  onClose,
  mode,
  allowLocalImport = true,
  providerMeta = null,
  maxImportFiles = 200,
  defaultImageExtensions = ".jpg,.jpeg,.png",
  onDataset,
}: {
  open: boolean;
  onClose: () => void;
  mode: "images" | "yolo";
  allowLocalImport?: boolean;
  providerMeta?: DatasetProvidersMeta | null;
  maxImportFiles?: number;
  defaultImageExtensions?: string;
  onDataset: (dataset: ManagedDataset) => void;
}) {
  const fileRef = useRef<HTMLInputElement>(null);
  const [sourceType, setSourceType] = useState<SourceType>("folder");
  const [source, setSource] = useState("");
  const [provider, setProvider] = useState<DatasetProvider>("auto");
  const [version, setVersion] = useState("");
  const [format, setFormat] = useState("coco");
  const [revision, setRevision] = useState("main");
  const [subpath, setSubpath] = useState("");
  const [token, setToken] = useState("");
  const [username, setUsername] = useState("");
  const [saveCredentials, setSaveCredentials] = useState(false);
  const [recursive, setRecursive] = useState(true);
  const [maxItems, setMaxItems] = useState("");
  const [imageExtensions, setImageExtensions] = useState(defaultImageExtensions);
  const [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const isYolo = mode === "yolo";

  const detected = useMemo(
    () => (source.trim() ? detectImageProvider(source) : "auto"),
    [source],
  );
  const effectiveProvider: DatasetProvider =
    provider === "auto" ? detected : provider;
  const showCredentials =
    !isYolo && sourceType === "link" && isCredentialProvider(effectiveProvider);

  useEffect(() => {
    if (!open) return;
    setError(null);
  }, [open]);

  useEffect(() => {
    if (!busy) return;
    setElapsed(0);
    const timer = window.setInterval(() => setElapsed((v) => v + 1), 1000);
    return () => window.clearInterval(timer);
  }, [busy]);

  useEffect(() => {
    if (!busy) return;
    const before = (event: BeforeUnloadEvent) => event.preventDefault();
    window.addEventListener("beforeunload", before);
    return () => window.removeEventListener("beforeunload", before);
  }, [busy]);

  const parsedMax = useMemo(() => {
    const raw = maxItems.trim();
    if (!raw) return { value: undefined, error: "" };
    const n = Number(raw);
    if (!Number.isInteger(n) || n < 1 || n > Math.max(1, maxImportFiles)) {
      return {
        value: undefined,
        error: `Enter a whole number between 1 and ${Math.max(1, maxImportFiles)}.`,
      };
    }
    return { value: n, error: "" };
  }, [maxItems, maxImportFiles]);

  const canSubmit = Boolean(
    !busy &&
      (sourceType === "upload"
        ? file
        : source.trim() &&
          (sourceType !== "folder" || allowLocalImport) &&
          !parsedMax.error),
  );

  const selectSourceType = (next: SourceType) => {
    if (next === sourceType) return;
    setSourceType(next);
    setSource("");
    setFile(null);
    setError(null);
  };

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (!canSubmit) return;
    setBusy(true);
    setError(null);
    try {
      let dataset: ManagedDataset;
      if (isYolo) {
        const extensions = imageExtensions.trim() || ".jpg,.jpeg,.png";
        if (sourceType === "upload") {
          if (!file) return;
          dataset = await uploadYoloDataset(file, extensions);
        } else {
          dataset = (
            await importYoloDataset({
              source: source.trim(),
              source_type: sourceType === "folder" ? "path" : "url",
              provider: sourceType === "folder" ? "path" : "url",
              image_extensions: extensions,
            })
          ).dataset;
        }
      } else if (sourceType === "upload") {
        if (!file) return;
        dataset = await uploadImageDataset(file, parsedMax.value);
      } else if (sourceType === "folder") {
        dataset = (
          await importImageDataset({
            source: source.trim(),
            source_type: "path",
            provider: "path",
            recursive,
            max_items: parsedMax.value,
          })
        ).dataset;
      } else {
        const selectedProvider =
          provider === "auto" ? effectiveProvider : provider;
        dataset = (
          await importImageDataset({
            source: source.trim(),
            source_type: "url",
            provider: selectedProvider,
            recursive,
            max_items: parsedMax.value,
            version:
              selectedProvider === "kaggle" || selectedProvider === "roboflow"
                ? version.trim() || undefined
                : undefined,
            format:
              selectedProvider === "roboflow"
                ? format.trim() || undefined
                : undefined,
            revision:
              selectedProvider === "huggingface"
                ? revision.trim() || undefined
                : undefined,
            subpath:
              selectedProvider === "huggingface"
                ? subpath.trim() || undefined
                : undefined,
            token: isCredentialProvider(selectedProvider)
              ? token.trim()
              : undefined,
            username:
              selectedProvider === "kaggle" ? username.trim() : undefined,
            save_credentials:
              isCredentialProvider(selectedProvider) &&
              saveCredentials &&
              Boolean(token.trim()),
          })
        ).dataset;
      }
      onDataset(dataset);
      setSource("");
      setFile(null);
      setToken("");
      setUsername("");
      setSaveCredentials(false);
      setError(null);
      onClose();
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : isYolo
            ? "Dataset validation failed."
            : "Dataset import failed.",
      );
    } finally {
      setBusy(false);
    }
  };

  const sourceOptions: { value: SourceType; label: string; icon: React.ReactNode }[] = [
    { value: "folder", label: "Server folder", icon: <FolderOpen size={15} /> },
    { value: "link", label: "Link / URL", icon: <Link2 size={15} /> },
    { value: "upload", label: "Archive upload", icon: <UploadCloud size={15} /> },
  ];

  return (
    <Drawer
      open={open}
      onClose={onClose}
      title={
        <span className="flex items-center gap-2">
          <Sparkles size={16} style={{ color: "var(--accent)" }} />
          Import dataset
        </span>
      }
    >
      <form className="flex flex-col gap-5" onSubmit={(event) => void submit(event)}>
        <section>
          <div className="mb-2 flex items-center justify-between gap-2">
            <span
              className="text-[11px] font-semibold uppercase tracking-wide"
              style={{ color: "var(--muted)" }}
            >
              Dataset source
            </span>
            <Badge tone="neutral">{isYolo ? "YOLO dataset" : "Image dataset"}</Badge>
          </div>
          <div
            role="group"
            aria-label={`${isYolo ? "YOLO" : "Image"} dataset source type`}
            className="grid grid-cols-3 gap-2"
          >
            {sourceOptions.map((option) => {
              const active = sourceType === option.value;
              return (
                <button
                  key={option.value}
                  type="button"
                  aria-pressed={active}
                  disabled={busy}
                  onClick={() => selectSourceType(option.value)}
                  className={cx(
                    "flex min-h-[42px] items-center justify-center gap-1.5 rounded-xl border px-2 py-2 text-xs font-semibold transition-colors",
                    "focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2",
                    "disabled:cursor-not-allowed disabled:opacity-50",
                  )}
                  style={{
                    outlineColor: "var(--accent)",
                    background: active
                      ? "color-mix(in srgb, var(--accent) 14%, transparent)"
                      : "var(--surface-2)",
                    borderColor: active ? "var(--accent)" : "var(--border)",
                    color: active ? "var(--accent)" : "var(--text-soft)",
                  }}
                >
                  {option.icon}
                  <span className="truncate">{option.label}</span>
                </button>
              );
            })}
          </div>
        </section>

        {sourceType === "upload" ? (
          <section>
            <label
              htmlFor="source-dataset-file"
              className="mb-1 block text-[11px] font-semibold"
              style={{ color: "var(--text-soft)" }}
            >
              Dataset archive
            </label>
            <input
              id="source-dataset-file"
              ref={fileRef}
              type="file"
              accept=".zip,.tar,.tar.gz,.tgz,.tar.bz2,.tbz2"
              className="hidden"
              disabled={busy}
              onChange={(event) => {
                setFile(event.target.files?.[0] || null);
                setError(null);
                event.target.value = "";
              }}
            />
            <button
              type="button"
              disabled={busy}
              onClick={() => fileRef.current?.click()}
              className="flex w-full items-center gap-3 rounded-xl border-2 border-dashed px-3 py-4 text-left transition-colors hover:bg-[var(--surface-3)] disabled:cursor-not-allowed disabled:opacity-50"
              style={{
                borderColor: file ? "var(--accent)" : "var(--border-strong)",
                background: "var(--surface-2)",
              }}
            >
              <span
                className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg"
                style={{
                  background: "color-mix(in srgb, var(--accent) 12%, transparent)",
                  color: "var(--accent)",
                }}
              >
                <UploadCloud size={17} />
              </span>
              <span className="min-w-0 flex-1">
                <span
                  className="block truncate text-[13px] font-semibold"
                  style={{ color: "var(--text)" }}
                >
                  {file ? file.name : "Choose a .zip or .tar archive"}
                </span>
                <span
                  className="block truncate text-[11px]"
                  style={{ color: "var(--muted)" }}
                >
                  {file
                    ? `${(file.size / (1024 * 1024)).toFixed(1)} MB · click to replace`
                    : "The archive is validated before the dataset is accepted."}
                </span>
              </span>
            </button>
            {file ? (
              <button
                type="button"
                disabled={busy}
                onClick={() => setFile(null)}
                className="mt-1.5 text-[11px] font-semibold underline underline-offset-2 disabled:opacity-50"
                style={{ color: "var(--muted)" }}
              >
                Clear file
              </button>
            ) : null}
          </section>
        ) : (
          <section>
            <label
              htmlFor="source-dataset-input"
              className="mb-1 block text-[11px] font-semibold"
              style={{ color: "var(--text-soft)" }}
            >
              {sourceType === "folder"
                ? isYolo
                  ? "Server YOLO dataset folder"
                  : "Server image folder"
                : isYolo
                  ? "Direct archive URL"
                  : "Dataset link or URL"}
            </label>
            <input
              id="source-dataset-input"
              value={source}
              onChange={(event) => {
                setSource(event.target.value);
                setError(null);
              }}
              placeholder={
                sourceType === "folder"
                  ? isYolo
                    ? "/data/yolo-dataset"
                    : "/data/images"
                  : "https://example.com/dataset.zip"
              }
              disabled={busy}
              autoComplete="off"
              spellCheck={false}
              className="input !py-2.5 font-mono text-[12.5px]"
            />
            <div className="mt-1.5 text-[11px]" style={{ color: "var(--muted)" }}>
              {sourceType === "folder"
                ? isYolo
                  ? "Folder containing data.yaml and matching images/labels folders or splits."
                  : "Folder of images on the server. It is validated and used directly without saving a dataset."
                : isYolo
                  ? "Direct link to a YOLO .zip/.tar archive; redirects and private addresses are checked."
                  : "Kaggle, Hugging Face, Roboflow, direct image/archive URL or manifest link."}
            </div>
            {sourceType === "folder" && !allowLocalImport ? (
              <div
                className="mt-2 flex items-start gap-1.5 text-[11px]"
                style={{ color: "var(--warn)" }}
              >
                <AlertCircle size={13} className="mt-0.5 shrink-0" />
                <span>
                  Server folder import is disabled. Use a link/URL or upload an
                  archive instead.
                </span>
              </div>
            ) : null}
          </section>
        )}

        {!isYolo && sourceType === "link" ? (
          <section>
            <label
              htmlFor="source-dataset-provider"
              className="mb-1 block text-[11px] font-semibold"
              style={{ color: "var(--text-soft)" }}
            >
              Provider
            </label>
            <Select
              id="source-dataset-provider"
              value={provider}
              onChange={(event) =>
                setProvider(event.target.value as DatasetProvider)
              }
              disabled={busy}
              className="!py-2 text-xs"
            >
              {IMAGE_PROVIDERS.map((option) => (
                <option key={option.value} value={option.value}>
                  {option.label}
                </option>
              ))}
            </Select>
            <div className="mt-1 text-[11px]" style={{ color: "var(--muted)" }}>
              {provider === "auto" && source.trim()
                ? `Detected provider: ${PROVIDER_LABELS[effectiveProvider] || effectiveProvider}`
                : "Auto-detect works for Kaggle, Hugging Face and Roboflow links."}
            </div>
          </section>
        ) : null}

        {showCredentials ? (
          <section
            className="rounded-xl border p-3"
            style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-[13px] font-semibold" style={{ color: "var(--text)" }}>
                {PROVIDER_LABELS[effectiveProvider]} credentials
              </span>
              <Badge
                tone={
                  providerMeta &&
                  ((effectiveProvider === "kaggle" && providerMeta.kaggle.configured) ||
                    (effectiveProvider === "huggingface" &&
                      providerMeta.huggingface.configured) ||
                    (effectiveProvider === "roboflow" &&
                      providerMeta.roboflow.configured))
                    ? "ok"
                    : "neutral"
                }
              >
                Optional override
              </Badge>
            </div>
            <div className="mt-2 flex flex-col gap-2.5">
              {effectiveProvider === "kaggle" ? (
                <TextInput
                  value={username}
                  onChange={(event) => setUsername(event.target.value)}
                  placeholder="Kaggle username"
                  disabled={busy}
                  className="!py-2 text-[12.5px]"
                />
              ) : null}
              <TextInput
                type="password"
                value={token}
                onChange={(event) => setToken(event.target.value)}
                placeholder={
                  effectiveProvider === "huggingface"
                    ? "hf_… access token"
                    : effectiveProvider === "kaggle"
                      ? "Kaggle API key or bearer token"
                      : "Roboflow API key"
                }
                disabled={busy}
                className="!py-2 text-[12.5px]"
              />
              {token.trim() ? (
                <label
                  className="flex cursor-pointer items-start gap-2 text-[11.5px]"
                  style={{ color: "var(--text-soft)" }}
                >
                  <input
                    type="checkbox"
                    checked={saveCredentials}
                    onChange={(event) => setSaveCredentials(event.target.checked)}
                    disabled={busy}
                    className="mt-0.5"
                    style={{ accentColor: "var(--accent)" }}
                  />
                  <span>Save token on the server for future imports</span>
                </label>
              ) : null}
            </div>
          </section>
        ) : null}

        <details
          className="group rounded-xl border"
          style={{ borderColor: "var(--border)", background: "var(--surface)" }}
        >
          <summary
            className="flex cursor-pointer list-none items-center justify-between gap-2 px-3 py-2.5 text-xs font-semibold [&::-webkit-details-marker]:hidden"
            style={{ color: "var(--text-soft)" }}
          >
            <span>Advanced options</span>
            <ChevronDown
              size={15}
              className="transition-transform group-open:rotate-180"
              style={{ color: "var(--muted)" }}
            />
          </summary>
          <div
            className="flex flex-col gap-3 border-t px-3 py-3"
            style={{ borderColor: "var(--border)" }}
          >
            {isYolo ? (
              <div>
                <label
                  htmlFor="source-image-extensions"
                  className="mb-1 block text-[11px] font-semibold"
                  style={{ color: "var(--text-soft)" }}
                >
                  Image extensions
                </label>
                <TextInput
                  id="source-image-extensions"
                  value={imageExtensions}
                  onChange={(event) => setImageExtensions(event.target.value)}
                  placeholder=".jpg,.jpeg,.png"
                  disabled={busy}
                  className="!py-2 font-mono text-[12.5px]"
                />
              </div>
            ) : (
              <>
                {sourceType !== "upload" ? (
                  <Toggle
                    checked={recursive}
                    onChange={setRecursive}
                    label="Recursive import"
                    hint="Include images in nested folders."
                  />
                ) : null}
                <div>
                  <label
                    htmlFor="source-max-items"
                    className="mb-1 block text-[11px] font-semibold"
                    style={{ color: "var(--text-soft)" }}
                  >
                    Max images (optional)
                  </label>
                  <TextInput
                    id="source-max-items"
                    type="number"
                    min={1}
                    max={maxImportFiles}
                    value={maxItems}
                    onChange={(event) => setMaxItems(event.target.value)}
                    placeholder={`1–${maxImportFiles}`}
                    disabled={busy}
                    className="!py-2 text-[12.5px]"
                  />
                  {parsedMax.error ? (
                    <div className="mt-1 text-[11px]" style={{ color: "var(--danger)" }}>
                      {parsedMax.error}
                    </div>
                  ) : null}
                </div>
                {sourceType === "link" ? (
                  <div className="grid grid-cols-2 gap-2">
                    {(provider === "kaggle" ||
                      provider === "roboflow" ||
                      (provider === "auto" &&
                        (effectiveProvider === "kaggle" ||
                          effectiveProvider === "roboflow"))) && (
                      <TextInput
                        value={version}
                        onChange={(event) => setVersion(event.target.value)}
                        placeholder="Version (optional)"
                        disabled={busy}
                        className="!py-2 text-[12px]"
                      />
                    )}
                    {(provider === "roboflow" ||
                      (provider === "auto" && effectiveProvider === "roboflow")) && (
                      <TextInput
                        value={format}
                        onChange={(event) => setFormat(event.target.value)}
                        placeholder="Format (coco)"
                        disabled={busy}
                        className="!py-2 text-[12px]"
                      />
                    )}
                    {(provider === "huggingface" ||
                      (provider === "auto" && effectiveProvider === "huggingface")) && (
                      <>
                        <TextInput
                          value={revision}
                          onChange={(event) => setRevision(event.target.value)}
                          placeholder="Revision (main)"
                          disabled={busy}
                          className="!py-2 text-[12px]"
                        />
                        <TextInput
                          value={subpath}
                          onChange={(event) => setSubpath(event.target.value)}
                          placeholder="Subpath (optional)"
                          disabled={busy}
                          className="!py-2 text-[12px]"
                        />
                      </>
                    )}
                  </div>
                ) : null}
              </>
            )}
          </div>
        </details>

        <div
          className="flex items-start gap-2 rounded-xl border px-3 py-2.5 text-[11.5px]"
          style={{
            borderColor: "var(--border)",
            background: "var(--surface-2)",
            color: "var(--muted)",
          }}
        >
          <Info size={14} className="mt-0.5 shrink-0" />
          <span>
            {isYolo
              ? "The server validates data.yaml, class names and matching image/label pairs with at least one non-empty label before accepting the dataset. Source files are never modified."
              : "Images are validated and grouped into a saved, reusable image dataset without modifying the original source files."}
          </span>
        </div>

        {error ? (
          <div
            role="alert"
            className="flex items-start gap-2 rounded-xl border px-3 py-2.5 text-xs"
            style={{
              borderColor: "color-mix(in srgb, var(--danger) 40%, var(--border))",
              background: "color-mix(in srgb, var(--danger) 8%, transparent)",
              color: "var(--text-soft)",
            }}
          >
            <AlertCircle
              size={15}
              className="mt-0.5 shrink-0"
              style={{ color: "var(--danger)" }}
            />
            <span className="break-words">{error}</span>
          </div>
        ) : null}

        {busy ? (
          <div
            role="status"
            aria-live="polite"
            className="rounded-xl border px-3 py-3"
            style={{
              borderColor: "color-mix(in srgb, var(--accent) 35%, var(--border))",
              background: "color-mix(in srgb, var(--accent) 7%, transparent)",
            }}
          >
            <div className="flex items-center gap-2 text-[13px] font-semibold" style={{ color: "var(--text)" }}>
              <Loader2
                size={15}
                className="shrink-0 animate-spin"
                style={{ color: "var(--accent)" }}
              />
              <span>
                {isYolo
                  ? "Validating and staging YOLO dataset…"
                  : "Validating and importing images…"}
              </span>
              <span
                className="ml-auto shrink-0 font-mono text-xs"
                style={{ color: "var(--muted)" }}
              >
                {elapsedLabel(elapsed)}
              </span>
            </div>
          </div>
        ) : null}

        <Button
          type="submit"
          loading={busy}
          disabled={!canSubmit || !open}
          className="!w-full !py-2.5 text-[13px]"
        >
          {busy
            ? isYolo
              ? "Validating…"
              : "Importing…"
            : "Validate and use dataset"}
        </Button>
      </form>
    </Drawer>
  );
}
