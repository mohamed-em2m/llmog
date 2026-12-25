import { useMemo, useRef, useState, type FormEvent, type ReactNode } from "react";
import {
  CheckCircle2,
  FolderOpen,
  ImagePlus,
  Loader2,
  Trash2,
  UploadCloud,
} from "lucide-react";
import type {
  DatasetProvider,
  DatasetProvidersMeta,
  UploadItem,
} from "../lib/types";
import { withToken } from "../lib/api";
import { cx } from "../lib/format";
import { Badge, Button, EmptyState, IconButton, Select, TextInput } from "./ui";

interface ImportNote {
  tone: "ok" | "warn" | "danger";
  text: string;
}

export interface DatasetImportInput {
  source: string;
  provider: DatasetProvider;
  version: string;
  format: string;
  revision: string;
  subpath: string;
  token: string;
  username: string;
  saveCredentials: boolean;
}

const PROVIDER_OPTIONS: { value: DatasetProvider; label: string }[] = [
  { value: "auto", label: "Auto" },
  { value: "path", label: "Path" },
  { value: "url", label: "URL" },
  { value: "kaggle", label: "Kaggle" },
  { value: "huggingface", label: "Hugging Face" },
  { value: "roboflow", label: "Roboflow" },
];

const PROVIDER_LABELS: Record<DatasetProvider, string> = {
  auto: "Auto",
  path: "Server path",
  url: "Direct URL",
  kaggle: "Kaggle",
  huggingface: "Hugging Face",
  roboflow: "Roboflow",
};

function detectSourceProvider(source: string): DatasetProvider {
  const lower = source.trim().toLowerCase();
  if (lower.startsWith("kaggle:") || lower.includes("kaggle.com/datasets/")) {
    return "kaggle";
  }
  if (
    lower.startsWith("hf://") ||
    lower.includes("huggingface.co/datasets/")
  ) {
    return "huggingface";
  }
  if (
    lower.startsWith("roboflow://") ||
    lower.includes("universe.roboflow.com/")
  ) {
    return "roboflow";
  }
  if (lower.startsWith("http://") || lower.startsWith("https://")) {
    return "url";
  }
  return "path";
}

function sourcePlaceholder(provider: DatasetProvider): string {
  if (provider === "kaggle") {
    return "https://www.kaggle.com/datasets/owner/dataset or owner/dataset";
  }
  if (provider === "huggingface") {
    return "https://huggingface.co/datasets/org/repo or hf://datasets/org/repo";
  }
  if (provider === "roboflow") {
    return "https://universe.roboflow.com/workspace/project/dataset/1 or workspace/project/1";
  }
  if (provider === "path") return "/data/dataset or /data/dataset.zip";
  if (provider === "url") return "https://example.com/dataset.zip";
  return "Dataset URL, slug, /server/path, or https://…";
}

function isCredentialProvider(provider: DatasetProvider): boolean {
  return (
    provider === "kaggle" ||
    provider === "huggingface" ||
    provider === "roboflow"
  );
}

function CompactField({
  label,
  children,
}: {
  label: ReactNode;
  children: ReactNode;
}) {
  return (
    <label className="block">
      <span
        className="mb-1 block text-[10px] font-bold uppercase tracking-wide"
        style={{ color: "var(--muted)" }}
      >
        {label}
      </span>
      {children}
    </label>
  );
}

interface FsEntry {
  isFile: boolean;
  isDirectory: boolean;
  name: string;
  fullPath?: string;
  file?: (cb: (file: File) => void, err?: (e: unknown) => void) => void;
  createReader?: () => {
    readEntries: (cb: (entries: FsEntry[]) => void, err?: (e: unknown) => void) => void;
  };
}

async function readDroppedFiles(dt: DataTransfer): Promise<File[]> {
  const entries: FsEntry[] = [];
  for (const item of Array.from(dt.items || [])) {
    const getEntry = (
      item as DataTransferItem & { webkitGetAsEntry?: () => FsEntry | null }
    ).webkitGetAsEntry;
    const entry = getEntry ? getEntry.call(item) : null;
    if (entry) entries.push(entry);
  }
  if (!entries.length) return Array.from(dt.files || []);

  const files: File[] = [];
  const walk = async (entry: FsEntry): Promise<void> => {
    if (entry.isFile && entry.file) {
      const file = await new Promise<File>((resolve, reject) => {
        entry.file?.(resolve, reject);
      });
      if (entry.fullPath) {
        try {
          Object.defineProperty(file, "webkitRelativePath", {
            value: entry.fullPath.replace(/^\//, ""),
            configurable: true,
          });
        } catch {
          /* ignore read-only */
        }
      }
      files.push(file);
      return;
    }
    if (entry.isDirectory && entry.createReader) {
      const reader = entry.createReader();
      for (;;) {
        const batch = await new Promise<FsEntry[]>((resolve, reject) =>
          reader.readEntries(resolve, reject),
        );
        if (!batch.length) break;
        for (const child of batch) await walk(child);
      }
    }
  };
  for (const entry of entries) await walk(entry);
  return files;
}

export function ImageGallery({
  items,
  selected,
  onToggle,
  onClearSelection,
  onUpload,
  onDelete,
  uploading,
  maxImages,
  onImport,
  importing = false,
  importNote = null,
  maxImportMb,
  allowLocalImport = true,
  providerMeta = null,
}: {
  items: UploadItem[];
  selected: Set<string>;
  onToggle: (id: string) => void;
  onClearSelection?: () => void;
  onUpload: (files: File[]) => void;
  onDelete: (id: string) => void;
  uploading: boolean;
  maxImages: number;
  onImport?: (
    input: DatasetImportInput,
    options: { queue: boolean },
  ) => void | boolean | Promise<void | boolean>;
  importing?: boolean;
  importNote?: ImportNote | null;
  maxImportMb?: number;
  allowLocalImport?: boolean;
  providerMeta?: DatasetProvidersMeta | null;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const folderRef = useRef<HTMLInputElement>(null);
  const [dragOver, setDragOver] = useState(false);
  const [provider, setProvider] = useState<DatasetProvider>("auto");
  const [source, setSource] = useState("");
  const [queueAfter, setQueueAfter] = useState(true);
  const [version, setVersion] = useState("");
  const [format, setFormat] = useState("coco");
  const [revision, setRevision] = useState("main");
  const [subpath, setSubpath] = useState("");
  const [token, setToken] = useState("");
  const [username, setUsername] = useState("");
  const [saveCredentials, setSaveCredentials] = useState(false);

  const detected = useMemo(() => detectSourceProvider(source), [source]);
  const roboflowFormats = useMemo(() => {
    const raw = providerMeta?.roboflow_formats?.length
      ? providerMeta.roboflow_formats
      : ["coco", "yolov8", "yolov11", "voc", "folder"];
    return Array.from(new Set(["coco", ...raw]));
  }, [providerMeta]);

  const handleFiles = (files: FileList | File[] | null) => {
    const list = files ? Array.from(files) : [];
    if (!list.length) return;
    onUpload(list);
  };

  const selectProvider = (next: DatasetProvider) => {
    if (next === provider) return;
    setProvider(next);
    setToken("");
    setUsername("");
    setSaveCredentials(false);
  };

  const submitImport = async (event: FormEvent) => {
    event.preventDefault();
    const trimmed = source.trim();
    if (!trimmed || importing || !onImport) return;
    const credProvider = isCredentialProvider(provider);
    const payload: DatasetImportInput = {
      source: trimmed,
      provider,
      version:
        provider === "kaggle" || provider === "roboflow" ? version.trim() : "",
      format: provider === "roboflow" ? format.trim() || "coco" : "",
      revision: provider === "huggingface" ? revision.trim() : "",
      subpath: provider === "huggingface" ? subpath.trim() : "",
      token: credProvider ? token.trim() : "",
      username: provider === "kaggle" ? username.trim() : "",
      saveCredentials:
        credProvider && saveCredentials && Boolean(token.trim()),
    };
    try {
      const outcome = await onImport(payload, { queue: queueAfter });
      if (outcome !== false) {
        setSource("");
        setToken("");
        setUsername("");
        setSaveCredentials(false);
      }
    } catch {
      /* The parent displays import errors in the note below. */
    }
  };

  const noteTone =
    importNote?.tone === "danger"
      ? "var(--danger)"
      : importNote?.tone === "warn"
        ? "var(--warn)"
        : "var(--ok)";

  const kaggleMeta = providerMeta?.kaggle;
  const hfMeta = providerMeta?.huggingface;
  const roboflowMeta = providerMeta?.roboflow;
  const hasEnteredToken = Boolean(token.trim());
  const kaggleReady = Boolean(kaggleMeta?.configured || hasEnteredToken);
  const hfReady = Boolean(hfMeta?.configured || hasEnteredToken);
  const roboflowReady = Boolean(roboflowMeta?.configured || hasEnteredToken);

  return (
    <div className="flex flex-col gap-3">
      <div
        className={cx(
          "flex flex-col items-center justify-center gap-2 rounded-xl border-2 border-dashed px-4 py-5 text-center transition-colors",
        )}
        style={{
          borderColor: dragOver ? "var(--accent)" : "var(--border-strong)",
          background: dragOver
            ? "color-mix(in srgb, var(--accent) 8%, transparent)"
            : "var(--surface-2)",
        }}
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          void readDroppedFiles(e.dataTransfer).then(handleFiles);
        }}
      >
        {uploading ? (
          <Loader2 size={22} className="animate-spin" style={{ color: "var(--accent)" }} />
        ) : (
          <UploadCloud size={22} style={{ color: "var(--accent)" }} />
        )}
        <div className="text-xs font-semibold" style={{ color: "var(--text)" }}>
          {uploading
            ? "Uploading images…"
            : "Drop images, folders, or archives here"}
        </div>
        <div className="text-[11px]" style={{ color: "var(--muted)" }}>
          Up to {maxImages} images per batch · JPEG, PNG, WebP, BMP, TIFF · ZIP/TAR archives
        </div>
        <div className="flex flex-wrap items-center justify-center gap-2">
          <Button
            variant="ghost"
            onClick={() => inputRef.current?.click()}
            className="!px-3 !py-1.5 text-xs"
            disabled={uploading}
          >
            <ImagePlus size={14} /> Browse
          </Button>
          <Button
            variant="ghost"
            onClick={() => folderRef.current?.click()}
            className="!px-3 !py-1.5 text-xs"
            disabled={uploading}
          >
            <FolderOpen size={14} /> Folder
          </Button>
        </div>
        <input
          ref={inputRef}
          type="file"
          multiple
          accept="image/*,.zip,.tar,.tgz,.gz,.bz2"
          className="hidden"
          onChange={(e) => {
            handleFiles(e.target.files);
            e.target.value = "";
          }}
        />
        <input
          ref={folderRef}
          type="file"
          multiple
          className="hidden"
          {...({ webkitdirectory: "", directory: "" } as Record<string, string>)}
          onChange={(e) => {
            handleFiles(e.target.files);
            e.target.value = "";
          }}
        />
      </div>

      {onImport ? (
        <details
          className="rounded-xl border"
          style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
        >
          <summary
            className="flex cursor-pointer list-none items-center justify-between gap-2 px-3 py-2.5 text-xs font-semibold [&::-webkit-details-marker]:hidden"
            style={{ color: "var(--text)" }}
          >
            <span className="flex items-center gap-2">
              <FolderOpen size={14} style={{ color: "var(--accent)" }} />
              Import dataset
            </span>
            <span
              className="text-[10px] font-medium"
              style={{ color: "var(--muted)" }}
            >
              Kaggle · HF · Roboflow · URL
            </span>
          </summary>
          <form
            className="flex flex-col gap-2.5 border-t px-3 py-3"
            style={{ borderColor: "var(--border)" }}
            onSubmit={(e) => void submitImport(e)}
          >
            <div>
              <div
                className="mb-1.5 text-[10px] font-bold uppercase tracking-wide"
                style={{ color: "var(--muted)" }}
              >
                Provider
              </div>
              <div
                className="grid grid-cols-3 gap-1"
                role="group"
                aria-label="Dataset provider"
              >
                {PROVIDER_OPTIONS.map((option) => {
                  const active = provider === option.value;
                  return (
                    <button
                      key={option.value}
                      type="button"
                      aria-pressed={active}
                      disabled={importing}
                      onClick={() => selectProvider(option.value)}
                      className="rounded-lg border px-1.5 py-1.5 text-[10.5px] font-semibold transition-colors disabled:cursor-not-allowed disabled:opacity-50"
                      style={{
                        background: active
                          ? "color-mix(in srgb, var(--accent) 16%, transparent)"
                          : "var(--surface)",
                        borderColor: active ? "var(--accent)" : "var(--border)",
                        color: active ? "var(--accent)" : "var(--text-soft)",
                      }}
                    >
                      {option.label}
                    </button>
                  );
                })}
              </div>
            </div>

            <div>
              <div className="mb-1 flex items-center justify-between gap-2">
                <label
                  htmlFor="dataset-import-source"
                  className="text-[10px] font-bold uppercase tracking-wide"
                  style={{ color: "var(--muted)" }}
                >
                  Dataset / source
                </label>
                {provider === "auto" && source.trim() ? (
                  <span
                    className="flex items-center gap-1 text-[10px]"
                    style={{ color: "var(--muted)" }}
                  >
                    Detected:
                    <Badge
                      tone={
                        detected === "kaggle" ||
                        detected === "huggingface" ||
                        detected === "roboflow"
                          ? "accent"
                          : "neutral"
                      }
                    >
                      {PROVIDER_LABELS[detected]}
                    </Badge>
                  </span>
                ) : provider !== "auto" ? (
                  <Badge tone="neutral">{PROVIDER_LABELS[provider]}</Badge>
                ) : null}
              </div>
              <div className="flex gap-2">
                <TextInput
                  id="dataset-import-source"
                  value={source}
                  onChange={(e) => setSource(e.target.value)}
                  placeholder={sourcePlaceholder(provider)}
                  aria-label="Dataset path, URL or identifier"
                  className="!py-1.5 text-xs"
                  disabled={importing}
                />
                <Button
                  type="submit"
                  className="!px-3 !py-1.5 text-xs"
                  loading={importing}
                  disabled={!source.trim()}
                >
                  Import
                </Button>
              </div>
              {provider === "auto" &&
              source.trim() &&
              (detected === "kaggle" ||
                detected === "huggingface" ||
                detected === "roboflow") ? (
                <div
                  className="mt-1 text-[10px] leading-relaxed"
                  style={{ color: "var(--muted)" }}
                >
                  Auto-detected from the link. Select the{" "}
                  {PROVIDER_LABELS[detected]} tab to add a token or
                  provider-specific options.
                </div>
              ) : null}
            </div>

            {provider === "kaggle" ? (
              <div
                className="flex flex-col gap-2 rounded-lg border p-2.5"
                style={{ borderColor: "var(--border)", background: "var(--surface)" }}
              >
                <div className="flex items-center justify-between gap-2">
                  <span
                    className="text-[10px] font-bold uppercase tracking-wide"
                    style={{ color: "var(--muted)" }}
                  >
                    Kaggle credentials
                  </span>
                  {kaggleReady ? (
                    <Badge tone="ok">Configured</Badge>
                  ) : (
                    <Badge tone="warn">Token needed</Badge>
                  )}
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <CompactField label="Version (optional)">
                    <TextInput
                      value={version}
                      onChange={(e) => setVersion(e.target.value)}
                      placeholder="latest"
                      inputMode="numeric"
                      className="!py-1.5 text-xs"
                      disabled={importing}
                    />
                  </CompactField>
                  <CompactField label="Username">
                    <TextInput
                      value={username}
                      onChange={(e) => setUsername(e.target.value)}
                      placeholder="needed for API keys"
                      autoComplete="username"
                      className="!py-1.5 text-xs"
                      disabled={importing}
                    />
                  </CompactField>
                </div>
                <CompactField label="API key / bearer token">
                  <TextInput
                    type="password"
                    value={token}
                    onChange={(e) => setToken(e.target.value)}
                    placeholder={
                      kaggleMeta?.configured
                        ? "Using saved/env token — enter to override"
                        : "Kaggle API key or KGAT_… token"
                    }
                    autoComplete="new-password"
                    className="!py-1.5 text-xs"
                    disabled={importing}
                  />
                </CompactField>
                <div
                  className="text-[10px] leading-relaxed"
                  style={{ color: "var(--muted)" }}
                >
                  Basic auth uses username + API key; KGAT_… tokens can be used
                  alone. Falls back to KAGGLE_USERNAME / KAGGLE_KEY or
                  KAGGLE_API_TOKEN.
                </div>
              </div>
            ) : null}

            {provider === "huggingface" ? (
              <div
                className="flex flex-col gap-2 rounded-lg border p-2.5"
                style={{ borderColor: "var(--border)", background: "var(--surface)" }}
              >
                <div className="flex items-center justify-between gap-2">
                  <span
                    className="text-[10px] font-bold uppercase tracking-wide"
                    style={{ color: "var(--muted)" }}
                  >
                    Hugging Face options
                  </span>
                  {hfReady ? (
                    <Badge tone="ok">Token configured</Badge>
                  ) : (
                    <Badge tone="info">Optional for public datasets</Badge>
                  )}
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <CompactField label="Revision">
                    <TextInput
                      value={revision}
                      onChange={(e) => setRevision(e.target.value)}
                      placeholder="main"
                      className="!py-1.5 text-xs"
                      disabled={importing}
                    />
                  </CompactField>
                  <CompactField label="Subfolder / file">
                    <TextInput
                      value={subpath}
                      onChange={(e) => setSubpath(e.target.value)}
                      placeholder="optional path"
                      className="!py-1.5 text-xs"
                      disabled={importing}
                    />
                  </CompactField>
                </div>
                <CompactField label="HF access token">
                  <TextInput
                    type="password"
                    value={token}
                    onChange={(e) => setToken(e.target.value)}
                    placeholder={
                      hfMeta?.configured
                        ? "Using saved/env token — enter to override"
                        : "hf_… (for private or gated datasets)"
                    }
                    autoComplete="new-password"
                    className="!py-1.5 text-xs"
                    disabled={importing}
                  />
                </CompactField>
                <div
                  className="text-[10px] leading-relaxed"
                  style={{ color: "var(--muted)" }}
                >
                  Supports images, archives, and Parquet image columns. Falls
                  back to HF_TOKEN / HUGGINGFACE_HUB_TOKEN.
                </div>
              </div>
            ) : null}

            {provider === "roboflow" ? (
              <div
                className="flex flex-col gap-2 rounded-lg border p-2.5"
                style={{ borderColor: "var(--border)", background: "var(--surface)" }}
              >
                <div className="flex items-center justify-between gap-2">
                  <span
                    className="text-[10px] font-bold uppercase tracking-wide"
                    style={{ color: "var(--muted)" }}
                  >
                    Roboflow export options
                  </span>
                  {roboflowReady ? (
                    <Badge tone="ok">Configured</Badge>
                  ) : (
                    <Badge tone="warn">API key needed</Badge>
                  )}
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <CompactField label="Version (optional)">
                    <TextInput
                      value={version}
                      onChange={(e) => setVersion(e.target.value)}
                      placeholder="latest"
                      inputMode="numeric"
                      className="!py-1.5 text-xs"
                      disabled={importing}
                    />
                  </CompactField>
                  <CompactField label="Export format">
                    <Select
                      value={format}
                      onChange={(e) => setFormat(e.target.value)}
                      className="!py-1.5 text-xs"
                      disabled={importing}
                    >
                      {roboflowFormats.map((option) => (
                        <option key={option} value={option}>
                          {option}
                        </option>
                      ))}
                    </Select>
                  </CompactField>
                </div>
                <CompactField label="Roboflow API key">
                  <TextInput
                    type="password"
                    value={token}
                    onChange={(e) => setToken(e.target.value)}
                    placeholder={
                      roboflowMeta?.configured
                        ? "Using saved/env key — enter to override"
                        : "Roboflow private API key"
                    }
                    autoComplete="new-password"
                    className="!py-1.5 text-xs"
                    disabled={importing}
                  />
                </CompactField>
                <div
                  className="text-[10px] leading-relaxed"
                  style={{ color: "var(--muted)" }}
                >
                  Roboflow prepares the export before download, so this can take
                  a moment. Falls back to ROBOFLOW_API_KEY.
                </div>
              </div>
            ) : null}

            {isCredentialProvider(provider) ? (
              <div className="flex flex-col gap-1">
                <label
                  className={cx(
                    "flex cursor-pointer items-start gap-2 text-[11px]",
                    (!token.trim() || importing) && "cursor-not-allowed opacity-60",
                  )}
                  style={{ color: "var(--text-soft)" }}
                >
                  <input
                    type="checkbox"
                    checked={saveCredentials}
                    onChange={(e) => setSaveCredentials(e.target.checked)}
                    disabled={importing || !token.trim()}
                    className="mt-0.5"
                    style={{ accentColor: "var(--accent)" }}
                  />
                  Save token on server for future imports
                </label>
                <div
                  className="pl-5 text-[10px] leading-relaxed"
                  style={{ color: "var(--muted)" }}
                >
                  {token.trim()
                    ? "Stored locally in .web_data and masked in API responses."
                    : "Enter a token above to enable saving it on the server."}
                </div>
              </div>
            ) : null}

            <label
              className="flex cursor-pointer items-center gap-2 text-[11px]"
              style={{ color: "var(--text-soft)" }}
            >
              <input
                type="checkbox"
                checked={queueAfter}
                onChange={(e) => setQueueAfter(e.target.checked)}
                style={{ accentColor: "var(--accent)" }}
              />
              Add imported images to the batch queue automatically
            </label>

            {importing ? (
              <div
                className="flex items-center gap-2 rounded-lg border px-2.5 py-2 text-[11px]"
                style={{
                  borderColor: "color-mix(in srgb, var(--accent) 35%, var(--border))",
                  background: "color-mix(in srgb, var(--accent) 8%, transparent)",
                  color: "var(--text-soft)",
                }}
              >
                <Loader2
                  size={13}
                  className="shrink-0 animate-spin"
                  style={{ color: "var(--accent)" }}
                />
                Importing dataset… provider downloads and archive extraction can
                take a moment.
              </div>
            ) : null}

            <div
              className="text-[11px] leading-relaxed"
              style={{ color: "var(--muted)" }}
            >
              {provider === "kaggle" ||
              provider === "huggingface" ||
              provider === "roboflow"
                ? "Images are validated, deduplicated against the library, and added for selection."
                : `Direct image/archive links, JSON manifests and ${
                    allowLocalImport
                      ? "allowlisted server folders"
                      : "server paths (disabled by config)"
                  }.`}
              {maxImportMb ? ` Up to ${maxImportMb} MB per import.` : ""}
            </div>
          </form>
        </details>
      ) : null}

      {importNote ? (
        <div
          className="rounded-lg border px-3 py-2 text-[11px]"
          style={{
            borderColor: `color-mix(in srgb, ${noteTone} 35%, var(--border))`,
            background: `color-mix(in srgb, ${noteTone} 9%, transparent)`,
            color: "var(--text-soft)",
          }}
        >
          <span className="font-semibold" style={{ color: noteTone }}>
            Import:{" "}
          </span>
          {importNote.text}
        </div>
      ) : null}

      <div className="flex items-center justify-between gap-2">
        <span
          className="text-xs font-bold uppercase tracking-wide"
          style={{ color: "var(--muted)" }}
        >
          Library
        </span>
        <div className="flex items-center gap-2">
          <Badge tone={selected.size ? "accent" : "neutral"}>
            {selected.size}/{items.length} selected
          </Badge>
          {selected.size > 0 && onClearSelection ? (
            <button
              type="button"
              onClick={onClearSelection}
              className="text-[11px] font-semibold underline underline-offset-2"
              style={{ color: "var(--muted)" }}
            >
              Clear selection
            </button>
          ) : null}
        </div>
      </div>

      {items.length ? (
        <div className="scroll-thin grid max-h-[300px] grid-cols-2 gap-2 overflow-auto pr-1 sm:grid-cols-3">
          {items.map((item) => {
            const active = selected.has(item.id);
            return (
              <div
                key={item.id}
                className={cx(
                  "group relative cursor-pointer overflow-hidden rounded-xl border transition-shadow",
                  active && "ring-2",
                )}
                style={{
                  borderColor: active ? "var(--accent)" : "var(--border)",
                  boxShadow: active
                    ? "0 0 0 2px color-mix(in srgb, var(--accent) 35%, transparent)"
                    : undefined,
                }}
                onClick={() => onToggle(item.id)}
              >
                <img
                  src={withToken(item.thumb_url)}
                  alt={item.name}
                  className="h-24 w-full object-cover"
                  loading="lazy"
                />
                <div
                  className="absolute inset-x-0 bottom-0 truncate px-2 py-1 text-[10px] font-semibold"
                  style={{ background: "rgba(10,8,6,0.72)", color: "#f6eee3" }}
                  title={item.name}
                >
                  {item.name}
                </div>
                {active ? (
                  <div className="absolute right-1.5 top-1.5">
                    <CheckCircle2 size={17} color="var(--accent)" fill="var(--surface)" />
                  </div>
                ) : null}
                <div className="absolute left-1.5 top-1.5 opacity-0 transition-opacity group-hover:opacity-100">
                  <IconButton
                    onClick={(e) => {
                      e.stopPropagation();
                      onDelete(item.id);
                    }}
                    title="Remove image"
                    className="!h-7 !w-7"
                  >
                    <Trash2 size={13} />
                  </IconButton>
                </div>
              </div>
            );
          })}
        </div>
      ) : (
        <EmptyState
          icon={<ImagePlus size={22} />}
          title="No images yet"
          description="Uploaded images are cached locally so you can re-run them without uploading again."
        />
      )}
    </div>
  );
}
