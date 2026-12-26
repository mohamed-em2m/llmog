import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type FormEvent,
  type ReactNode,
} from "react";
import {
  AlertCircle,
  BarChart3,
  CheckCircle2,
  ChevronDown,
  ClipboardPaste,
  FolderOpen,
  Info,
  Link2,
  Loader2,
  ScanEye,
  Settings2,
  ShieldCheck,
  Smile,
  Sparkles,
  UploadCloud,
  X,
} from "lucide-react";
import type {
  DatasetImportResult,
  DatasetProvider,
  DatasetProvidersMeta,
  YoloDataset,
} from "../lib/types";
import { importYoloDataset, uploadYoloDataset } from "../lib/api";
import { cx } from "../lib/format";
import { Badge, Button, Drawer, IconButton, Select, TextInput, Toggle } from "./ui";

export interface ImportNote {
  tone: "ok" | "warn" | "danger";
  text: string;
  result?: DatasetImportResult;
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
  maxItems?: number;
  recursive?: boolean;
}

const PROVIDER_OPTIONS: {
  value: DatasetProvider;
  label: string;
  icon: ReactNode;
  hint: string;
}[] = [
  { value: "auto", label: "Auto", icon: <Sparkles size={15} />, hint: "Detect from the link" },
  { value: "kaggle", label: "Kaggle", icon: <BarChart3 size={15} />, hint: "Kaggle dataset" },
  { value: "huggingface", label: "Hugging Face", icon: <Smile size={15} />, hint: "Hugging Face dataset" },
  { value: "roboflow", label: "Roboflow", icon: <ScanEye size={15} />, hint: "Roboflow Universe" },
  { value: "url", label: "URL", icon: <Link2 size={15} />, hint: "Direct image or archive URL" },
  { value: "path", label: "Path", icon: <FolderOpen size={15} />, hint: "Server-local folder or file" },
];

const PROVIDER_LABELS: Record<DatasetProvider, string> = {
  auto: "Auto",
  path: "Server path",
  url: "Direct URL",
  kaggle: "Kaggle",
  huggingface: "Hugging Face",
  roboflow: "Roboflow",
};

const CREDENTIAL_TITLES: Record<string, string> = {
  kaggle: "Kaggle",
  huggingface: "Hugging Face",
  roboflow: "Roboflow",
};

const CREDENTIAL_HELP: Record<string, string> = {
  kaggle:
    "Kaggle → Settings → API → Create New Token. Use your username + API key, or a KGAT_… bearer token. Falls back to KAGGLE_USERNAME / KAGGLE_KEY.",
  huggingface:
    "Create a read token at huggingface.co/settings/tokens. Gated datasets also need the license accepted on the dataset page. Falls back to HF_TOKEN.",
  roboflow:
    "Copy an API key from Roboflow → Settings → API Keys. Falls back to ROBOFLOW_API_KEY.",
};

const EXAMPLES: { label: string; provider: DatasetProvider; value: string }[] = [
  {
    label: "Kaggle",
    provider: "kaggle",
    value: "https://www.kaggle.com/datasets/owner/dataset",
  },
  {
    label: "Hugging Face",
    provider: "huggingface",
    value: "https://huggingface.co/datasets/org/repo",
  },
  {
    label: "Roboflow",
    provider: "roboflow",
    value: "https://universe.roboflow.com/workspace/project/dataset/1",
  },
  {
    label: "Direct URL",
    provider: "url",
    value: "https://example.com/dataset.zip",
  },
];

function detectSourceProvider(source: string): DatasetProvider {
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
    return "https://universe.roboflow.com/workspace/project/dataset/1";
  }
  if (provider === "path") return "/data/dataset or /data/dataset.zip";
  if (provider === "url") return "https://example.com/dataset.zip";
  return "Paste a Kaggle / Hugging Face / Roboflow link, URL, or server path";
}

function isCredentialProvider(provider: DatasetProvider): boolean {
  return (
    provider === "kaggle" ||
    provider === "huggingface" ||
    provider === "roboflow"
  );
}

function providerIcon(provider: DatasetProvider): ReactNode {
  return (
    PROVIDER_OPTIONS.find((option) => option.value === provider)?.icon ?? (
      <Sparkles size={15} />
    )
  );
}

function formatElapsed(seconds: number): string {
  const mins = Math.floor(seconds / 60);
  const secs = seconds % 60;
  return `${mins}:${String(secs).padStart(2, "0")}`;
}

function MiniField({
  label,
  htmlFor,
  hint,
  error,
  children,
  className,
}: {
  label: ReactNode;
  htmlFor?: string;
  hint?: ReactNode;
  error?: string;
  children: ReactNode;
  className?: string;
}) {
  return (
    <div className={className}>
      <label
        htmlFor={htmlFor}
        className="mb-1 block text-[11px] font-semibold"
        style={{ color: "var(--text-soft)" }}
      >
        {label}
      </label>
      {children}
      {error ? (
        <div className="mt-1 text-[11px]" style={{ color: "var(--danger)" }}>
          {error}
        </div>
      ) : hint ? (
        <div className="mt-1 text-[11px]" style={{ color: "var(--muted)" }}>
          {hint}
        </div>
      ) : null}
    </div>
  );
}

function StatTile({ label, value }: { label: string; value: number }) {
  return (
    <div
      className="rounded-xl border px-2.5 py-2"
      style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
    >
      <div
        className="text-[10px] font-semibold uppercase tracking-wide"
        style={{ color: "var(--muted)" }}
      >
        {label}
      </div>
      <div className="mt-0.5 text-base font-extrabold" style={{ color: "var(--text)" }}>
        {value}
      </div>
    </div>
  );
}

function ImportResultCard({ note }: { note: ImportNote }) {
  const result = note.result;
  if (!result) {
    return (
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
        <span>{note.text}</span>
      </div>
    );
  }
  const toneColor =
    note.tone === "ok"
      ? "var(--ok)"
      : note.tone === "warn"
        ? "var(--warn)"
        : "var(--danger)";
  const hiddenSkipped = Math.max(0, result.skipped_count - result.skipped.length);
  return (
    <section
      role="status"
      aria-live="polite"
      className="rounded-xl border px-3 py-3"
      style={{
        borderColor: `color-mix(in srgb, ${toneColor} 35%, var(--border))`,
        background: `color-mix(in srgb, ${toneColor} 7%, transparent)`,
      }}
    >
      <div className="flex items-start gap-2">
        <CheckCircle2
          size={16}
          className="mt-0.5 shrink-0"
          style={{ color: toneColor }}
        />
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <span
              className="text-[13px] font-semibold"
              style={{ color: "var(--text)" }}
            >
              {note.tone === "ok" ? "Import complete" : "Import finished with notes"}
            </span>
            <Badge tone="neutral">
              {PROVIDER_LABELS[(result.provider as DatasetProvider) || "auto"] ||
                result.provider ||
                "Import"}
            </Badge>
          </div>
          <div className="mt-0.5 break-words text-xs" style={{ color: "var(--muted)" }}>
            {note.text}
          </div>
        </div>
      </div>

      <div className="mt-3 grid grid-cols-3 gap-2">
        <StatTile label="Imported" value={result.imported} />
        <StatTile label="Skipped" value={result.skipped_count} />
        <StatTile label="Scanned" value={result.total_scanned} />
      </div>

      {result.truncated ? (
        <div
          className="mt-2 flex items-start gap-1.5 text-[11px]"
          style={{ color: "var(--warn)" }}
        >
          <Info size={13} className="mt-0.5 shrink-0" />
          <span>
            Stopped at the import limit of {result.limit} images. Import a narrower
            folder or a smaller sample to include the rest.
          </span>
        </div>
      ) : null}

      {result.skipped.length ? (
        <details className="group mt-2.5">
          <summary
            className="flex cursor-pointer list-none items-center justify-between gap-2 text-[11.5px] font-semibold [&::-webkit-details-marker]:hidden"
            style={{ color: "var(--text-soft)" }}
          >
            <span>Show skipped reasons ({result.skipped_count})</span>
            <ChevronDown
              size={14}
              className="transition-transform group-open:rotate-180"
              style={{ color: "var(--muted)" }}
            />
          </summary>
          <div className="scroll-thin mt-2 max-h-40 overflow-auto rounded-lg border" style={{ borderColor: "var(--border)" }}>
            {result.skipped.map((item, index) => (
              <div
                key={`${item.name}-${index}`}
                className="flex flex-col gap-0.5 border-b px-2.5 py-1.5 text-[11px] last:border-b-0"
                style={{ borderColor: "var(--border)" }}
              >
                <span
                  className="truncate font-semibold"
                  style={{ color: "var(--text-soft)" }}
                  title={item.name}
                >
                  {item.name}
                </span>
                <span style={{ color: "var(--muted)" }}>{item.reason}</span>
              </div>
            ))}
            {hiddenSkipped > 0 ? (
              <div
                className="px-2.5 py-1.5 text-[11px]"
                style={{ color: "var(--muted)" }}
              >
                …and {hiddenSkipped} more skipped.
              </div>
            ) : null}
          </div>
        </details>
      ) : null}
    </section>
  );
}

export function DatasetImportDrawer({
  open,
  onClose,
  mode = "images",
  onImport,
  importing = false,
  importNote = null,
  providerMeta = null,
  maxImportMb,
  maxImportFiles = 200,
  allowLocalImport = true,
  onYoloDataset,
  defaultImageExtensions = ".jpg,.jpeg,.png",
}: {
  open: boolean;
  onClose: () => void;
  mode?: "images" | "yolo";
  onImport?: (
    input: DatasetImportInput,
    options: { queue: boolean },
  ) => void | boolean | Promise<void | boolean>;
  importing?: boolean;
  importNote?: ImportNote | null;
  providerMeta?: DatasetProvidersMeta | null;
  maxImportMb?: number;
  maxImportFiles?: number;
  allowLocalImport?: boolean;
  onYoloDataset?: (dataset: YoloDataset) => void;
  defaultImageExtensions?: string;
}) {
  const [provider, setProvider] = useState<DatasetProvider>("auto");
  const [source, setSource] = useState("");
  const [queueAfter, setQueueAfter] = useState(false);
  const [version, setVersion] = useState("");
  const [format, setFormat] = useState("coco");
  const [revision, setRevision] = useState("main");
  const [subpath, setSubpath] = useState("");
  const [token, setToken] = useState("");
  const [username, setUsername] = useState("");
  const [saveCredentials, setSaveCredentials] = useState(false);
  const [showToken, setShowToken] = useState(false);
  const [maxItems, setMaxItems] = useState("");
  const [recursive, setRecursive] = useState(true);
  const [elapsed, setElapsed] = useState(0);
  const [submitted, setSubmitted] = useState(false);

  // YOLO dataset mode (reclassification) state.
  const yoloFileRef = useRef<HTMLInputElement>(null);
  const [yoloSourceType, setYoloSourceType] = useState<"path" | "url" | "upload">(
    "path",
  );
  const [yoloFile, setYoloFile] = useState<File | null>(null);
  const [yoloExtensions, setYoloExtensions] = useState(defaultImageExtensions);
  const [yoloImporting, setYoloImporting] = useState(false);
  const [yoloError, setYoloError] = useState<string | null>(null);

  const detected = useMemo(() => detectSourceProvider(source), [source]);
  const effective: DatasetProvider =
    provider === "auto" ? (source.trim() ? detected : "auto") : provider;

  const prevEffective = useRef(effective);
  useEffect(() => {
    if (prevEffective.current === effective) return;
    prevEffective.current = effective;
    setToken("");
    setUsername("");
    setSaveCredentials(false);
    setShowToken(false);
  }, [effective]);

  const busy = importing || yoloImporting;

  useEffect(() => {
    if (!open) return;
    setYoloError(null);
  }, [open]);

  useEffect(() => {
    if (!busy) return;
    setElapsed(0);
    const id = window.setInterval(() => setElapsed((value) => value + 1), 1000);
    return () => window.clearInterval(id);
  }, [busy]);

  const roboflowFormats = useMemo(() => {
    const raw = providerMeta?.roboflow_formats?.length
      ? providerMeta.roboflow_formats
      : ["coco", "yolov8", "yolov11", "voc", "folder"];
    return Array.from(new Set(["coco", ...raw]));
  }, [providerMeta]);

  const statusMeta =
    effective === "kaggle"
      ? providerMeta?.kaggle
      : effective === "huggingface"
        ? providerMeta?.huggingface
        : effective === "roboflow"
          ? providerMeta?.roboflow
          : undefined;
  const configured = Boolean(statusMeta?.configured);
  const needsToken = effective === "kaggle" || effective === "roboflow";
  const credProfile = isCredentialProvider(effective);
  const showCredentialForm = credProfile && (!configured || showToken || Boolean(token.trim()));

  const versionValue = version.trim();
  const versionValid = !versionValue || /^\d+$/.test(versionValue);
  const maxLimit = Math.max(1, maxImportFiles);
  const maxItemsValue = maxItems.trim();
  let parsedLimit: number | undefined;
  let limitError = "";
  if (maxItemsValue) {
    const parsed = Number(maxItemsValue);
    if (!Number.isInteger(parsed) || parsed < 1 || parsed > maxLimit) {
      limitError = `Enter a whole number between 1 and ${maxLimit}.`;
    } else {
      parsedLimit = parsed;
    }
  }
  const canSubmit = Boolean(
    source.trim() &&
      !importing &&
      versionValid &&
      !limitError &&
      (effective !== "path" || allowLocalImport),
  );

  const selectProvider = (next: DatasetProvider) => {
    if (next === provider) return;
    setProvider(next);
    setToken("");
    setUsername("");
    setSaveCredentials(false);
    setShowToken(false);
  };

  const applyExample = (example: { provider: DatasetProvider; value: string }) => {
    setProvider(example.provider);
    setSource(example.value);
    setSubmitted(false);
  };

  const pasteSource = async () => {
    try {
      const text = await navigator.clipboard.readText();
      if (text.trim()) setSource(text.trim());
    } catch {
      /* Clipboard access can be blocked; the user can paste manually. */
    }
  };

  const submitImport = async (event: FormEvent) => {
    event.preventDefault();
    setSubmitted(true);
    if (!canSubmit || !onImport) return;
    const trimmed = source.trim();
    const cred = isCredentialProvider(effective);
    const payload: DatasetImportInput = {
      source: trimmed,
      provider,
      version:
        effective === "kaggle" || effective === "roboflow" ? versionValue : "",
      format:
        effective === "roboflow" ? format.trim() || "coco" : "",
      revision: effective === "huggingface" ? revision.trim() : "",
      subpath: effective === "huggingface" ? subpath.trim() : "",
      token: cred ? token.trim() : "",
      username: effective === "kaggle" ? username.trim() : "",
      saveCredentials:
        cred && saveCredentials && Boolean(token.trim()),
      maxItems: parsedLimit,
      recursive: effective === "path" ? recursive : undefined,
    };
    try {
      const outcome = await onImport(payload, { queue: queueAfter });
      if (outcome !== false) {
        setSource("");
        setToken("");
        setUsername("");
        setSaveCredentials(false);
        setShowToken(false);
        setSubmitted(false);
      }
    } catch {
      /* The parent displays import errors in importNote. */
    }
  };

  const canSubmitYolo = Boolean(
    !yoloImporting &&
      !importing &&
      (yoloSourceType === "upload"
        ? Boolean(yoloFile)
        : source.trim().length > 0 &&
          (yoloSourceType !== "path" || allowLocalImport)),
  );

  const selectYoloSourceType = (next: "path" | "url" | "upload") => {
    if (next === yoloSourceType) return;
    setYoloSourceType(next);
    setSource("");
    setYoloFile(null);
    setYoloError(null);
  };

  const submitYoloImport = async (event: FormEvent) => {
    event.preventDefault();
    setSubmitted(true);
    if (!canSubmitYolo) return;
    setYoloImporting(true);
    setYoloError(null);
    const extensions = yoloExtensions.trim() || ".jpg,.jpeg,.png";
    try {
      let dataset: YoloDataset;
      if (yoloSourceType === "upload") {
        if (!yoloFile) return;
        dataset = await uploadYoloDataset(yoloFile, extensions);
      } else {
        dataset = (
          await importYoloDataset({
            source: source.trim(),
            source_type: yoloSourceType,
            provider: yoloSourceType,
            image_extensions: extensions,
          })
        ).dataset;
      }
      setSource("");
      setYoloFile(null);
      setSubmitted(false);
      onYoloDataset?.(dataset);
      onClose();
    } catch (err) {
      setYoloError(
        err instanceof Error ? err.message : "Dataset validation failed.",
      );
    } finally {
      setYoloImporting(false);
    }
  };

  if (mode === "yolo") {
    const yoloSourceOptions = [
      {
        value: "path" as const,
        label: "Server path",
        icon: <FolderOpen size={15} />,
        hint: "Folder or archive on the server",
      },
      {
        value: "url" as const,
        label: "Direct URL",
        icon: <Link2 size={15} />,
        hint: "Direct archive link",
      },
      {
        value: "upload" as const,
        label: "Upload archive",
        icon: <UploadCloud size={15} />,
        hint: "Upload a .zip or .tar archive",
      },
    ];
    return (
      <Drawer
        open={open}
        onClose={onClose}
        title={
          <span className="flex items-center gap-2">
            <Sparkles size={16} style={{ color: "var(--accent)" }} />
            Import YOLO dataset
          </span>
        }
      >
        <form
          className="flex flex-col gap-5"
          onSubmit={(event) => void submitYoloImport(event)}
        >
          <section>
            <div className="mb-2 flex items-center justify-between gap-2">
              <span
                className="text-[11px] font-semibold uppercase tracking-wide"
                style={{ color: "var(--muted)" }}
              >
                Dataset source
              </span>
              <Badge tone="neutral">YOLO</Badge>
            </div>
            <div
              role="group"
              aria-label="YOLO dataset source type"
              className="grid grid-cols-3 gap-2"
            >
              {yoloSourceOptions.map((option) => {
                const active = yoloSourceType === option.value;
                return (
                  <button
                    key={option.value}
                    type="button"
                    aria-pressed={active}
                    title={option.hint}
                    disabled={yoloImporting}
                    onClick={() => selectYoloSourceType(option.value)}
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

          {yoloSourceType === "upload" ? (
            <section>
              <label
                htmlFor="yolo-dataset-file"
                className="mb-1 block text-[11px] font-semibold"
                style={{ color: "var(--text-soft)" }}
              >
                Dataset archive
              </label>
              <input
                id="yolo-dataset-file"
                ref={yoloFileRef}
                type="file"
                accept=".zip,.tar,.tar.gz,.tgz,.tar.bz2,.tbz2"
                className="hidden"
                disabled={yoloImporting}
                onChange={(event) => {
                  const file = event.target.files?.[0] || null;
                  setYoloFile(file);
                  setYoloError(null);
                  event.target.value = "";
                }}
              />
              <button
                type="button"
                disabled={yoloImporting}
                onClick={() => yoloFileRef.current?.click()}
                className="flex w-full items-center gap-3 rounded-xl border-2 border-dashed px-3 py-4 text-left transition-colors hover:bg-[var(--surface-3)] disabled:cursor-not-allowed disabled:opacity-50"
                style={{
                  borderColor: yoloFile ? "var(--accent)" : "var(--border-strong)",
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
                    {yoloFile ? yoloFile.name : "Choose a .zip or .tar archive"}
                  </span>
                  <span
                    className="block truncate text-[11px]"
                    style={{ color: "var(--muted)" }}
                  >
                    {yoloFile
                      ? `${(yoloFile.size / (1024 * 1024)).toFixed(1)} MB · click to replace`
                      : "The archive is extracted to temporary storage and validated first."}
                  </span>
                </span>
              </button>
              {yoloFile ? (
                <button
                  type="button"
                  disabled={yoloImporting}
                  onClick={() => setYoloFile(null)}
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
                htmlFor="yolo-dataset-source"
                className="mb-1 block text-[11px] font-semibold"
                style={{ color: "var(--text-soft)" }}
              >
                {yoloSourceType === "path"
                  ? "Server dataset folder or archive"
                  : "Direct archive URL"}
              </label>
              <div className="relative">
                <span
                  className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2"
                  style={{ color: "var(--muted)" }}
                >
                  {yoloSourceType === "path" ? (
                    <FolderOpen size={15} />
                  ) : (
                    <Link2 size={15} />
                  )}
                </span>
                <input
                  id="yolo-dataset-source"
                  value={source}
                  onChange={(event) => {
                    setSource(event.target.value);
                    setYoloError(null);
                    setSubmitted(false);
                  }}
                  placeholder={
                    yoloSourceType === "path"
                      ? "/data/dataset or /data/dataset.zip"
                      : "https://example.com/dataset.zip"
                  }
                  aria-label={
                    yoloSourceType === "path"
                      ? "Server dataset folder or archive"
                      : "Direct archive URL"
                  }
                  autoComplete="off"
                  spellCheck={false}
                  disabled={yoloImporting}
                  className="input !py-2.5 !pl-9 !pr-20 font-mono text-[12.5px]"
                />
                <div className="absolute right-1.5 top-1/2 flex -translate-y-1/2 items-center gap-1">
                  {source ? (
                    <IconButton
                      type="button"
                      aria-label="Clear source"
                      title="Clear"
                      className="!h-7 !w-7"
                      disabled={yoloImporting}
                      onClick={() => setSource("")}
                    >
                      <X size={14} />
                    </IconButton>
                  ) : null}
                  <IconButton
                    type="button"
                    aria-label="Paste from clipboard"
                    title="Paste from clipboard"
                    className="!h-7 !w-7"
                    disabled={yoloImporting}
                    onClick={() => void pasteSource()}
                  >
                    <ClipboardPaste size={14} />
                  </IconButton>
                </div>
              </div>
              {yoloSourceType === "path" && !allowLocalImport ? (
                <div
                  className="mt-2 flex items-start gap-1.5 text-[11px]"
                  style={{ color: "var(--warn)" }}
                >
                  <AlertCircle size={13} className="mt-0.5 shrink-0" />
                  <span>
                    Server path import is disabled. Use an archive URL or upload
                    an archive instead.
                  </span>
                </div>
              ) : (
                <div
                  className="mt-1.5 text-[11px]"
                  style={{ color: "var(--muted)" }}
                >
                  {yoloSourceType === "path"
                    ? "A folder containing data.yaml with images/ and labels/ (or split folders), or a .zip/.tar archive inside the allowed dataset roots."
                    : "A direct link to a .zip, .tar, .tar.gz, .tgz, .tar.bz2 or .tbz2 archive. Redirects and private addresses are checked."}
                </div>
              )}
            </section>
          )}

          <details
            className="group rounded-xl border"
            style={{ borderColor: "var(--border)", background: "var(--surface)" }}
          >
            <summary
              className="flex cursor-pointer list-none items-center justify-between gap-2 px-3 py-2.5 text-xs font-semibold [&::-webkit-details-marker]:hidden"
              style={{ color: "var(--text-soft)" }}
            >
              <span className="flex items-center gap-2">
                <Settings2 size={14} style={{ color: "var(--muted)" }} />
                Advanced options
              </span>
              <ChevronDown
                size={15}
                className="transition-transform group-open:rotate-180"
                style={{ color: "var(--muted)" }}
              />
            </summary>
            <div
              className="border-t px-3 py-3"
              style={{ borderColor: "var(--border)" }}
            >
              <MiniField
                label="Image extensions"
                htmlFor="yolo-image-extensions"
                hint="Comma-separated extensions used to match images with label stems."
              >
                <TextInput
                  id="yolo-image-extensions"
                  value={yoloExtensions}
                  onChange={(event) => setYoloExtensions(event.target.value)}
                  placeholder=".jpg,.jpeg,.png"
                  className="!py-2 font-mono text-[12.5px]"
                  disabled={yoloImporting}
                />
              </MiniField>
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
              The server validates data.yaml, non-empty class names and matching
              image/label pairs with at least one non-empty label before accepting
              the dataset. Accepted archives are staged in managed storage; source
              files are never modified.
            </span>
          </div>

          {yoloError ? (
            <div
              role="alert"
              className="flex items-start gap-2 rounded-xl border px-3 py-2.5 text-xs"
              style={{
                borderColor:
                  "color-mix(in srgb, var(--danger) 40%, var(--border))",
                background:
                  "color-mix(in srgb, var(--danger) 8%, transparent)",
                color: "var(--text-soft)",
              }}
            >
              <AlertCircle
                size={15}
                className="mt-0.5 shrink-0"
                style={{ color: "var(--danger)" }}
              />
              <span className="break-words">{yoloError}</span>
            </div>
          ) : null}

          <Button
            type="submit"
            loading={yoloImporting}
            disabled={!canSubmitYolo || !open}
            className="!w-full !py-2.5 text-[13px]"
          >
            {yoloImporting ? "Validating…" : "Validate and use dataset"}
          </Button>

          {yoloImporting ? (
            <div
              role="status"
              aria-live="polite"
              className="rounded-xl border px-3 py-3"
              style={{
                borderColor:
                  "color-mix(in srgb, var(--accent) 35%, var(--border))",
                background:
                  "color-mix(in srgb, var(--accent) 7%, transparent)",
              }}
            >
              <div
                className="flex items-center gap-2 text-[13px] font-semibold"
                style={{ color: "var(--text)" }}
              >
                <Loader2
                  size={15}
                  className="shrink-0 animate-spin"
                  style={{ color: "var(--accent)" }}
                />
                <span className="min-w-0 truncate">
                  Validating and staging dataset…
                </span>
                <span
                  className="ml-auto shrink-0 font-mono text-xs"
                  style={{ color: "var(--muted)" }}
                >
                  {formatElapsed(elapsed)}
                </span>
              </div>
              <div
                className="mt-1 text-[11.5px] leading-relaxed"
                style={{ color: "var(--muted)" }}
              >
                Downloading or extracting the archive, checking data.yaml and
                counting matching images and non-empty labels.
              </div>
              <div
                className="mt-2 h-1 overflow-hidden rounded-full"
                style={{ background: "var(--surface-3)" }}
              >
                <div
                  className="h-full w-1/3 animate-pulse rounded-full"
                  style={{ background: "var(--accent)" }}
                />
              </div>
            </div>
          ) : null}
        </form>
      </Drawer>
    );
  }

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
      <form className="flex flex-col gap-5" onSubmit={(event) => void submitImport(event)}>
        {/* Provider selection */}
        <section>
          <div className="mb-2 flex items-center justify-between gap-2">
            <span
              className="text-[11px] font-semibold uppercase tracking-wide"
              style={{ color: "var(--muted)" }}
            >
              Source
            </span>
            {provider === "auto" && source.trim() ? (
              <span
                className="flex items-center gap-1.5 text-[11px]"
                style={{ color: "var(--muted)" }}
              >
                Detected
                <Badge
                  tone={isCredentialProvider(detected) ? "accent" : "neutral"}
                >
                  {PROVIDER_LABELS[detected]}
                </Badge>
              </span>
            ) : provider !== "auto" ? (
              <Badge tone="neutral">{PROVIDER_LABELS[provider]}</Badge>
            ) : null}
          </div>
          <div
            role="group"
            aria-label="Dataset provider"
            className="grid grid-cols-3 gap-2"
          >
            {PROVIDER_OPTIONS.map((option) => {
              const active = provider === option.value;
              return (
                <button
                  key={option.value}
                  type="button"
                  aria-pressed={active}
                  title={option.hint}
                  disabled={importing}
                  onClick={() => selectProvider(option.value)}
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

        {/* Source input */}
        <section>
          <label
            htmlFor="dataset-import-source"
            className="mb-1 block text-[11px] font-semibold"
            style={{ color: "var(--text-soft)" }}
          >
            Dataset link, identifier or path
          </label>
          <div className="relative">
            <span
              className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2"
              style={{ color: "var(--muted)" }}
            >
              {providerIcon(effective)}
            </span>
            <input
              id="dataset-import-source"
              value={source}
              onChange={(event) => {
                setSource(event.target.value);
                setSubmitted(false);
              }}
              placeholder={sourcePlaceholder(provider)}
              aria-label="Dataset link, identifier or path"
              autoComplete="off"
              spellCheck={false}
              disabled={importing}
              className="input !py-2.5 !pl-9 !pr-20 font-mono text-[12.5px]"
            />
            <div className="absolute right-1.5 top-1/2 flex -translate-y-1/2 items-center gap-1">
              {source ? (
                <IconButton
                  type="button"
                  aria-label="Clear source"
                  title="Clear"
                  className="!h-7 !w-7"
                  disabled={importing}
                  onClick={() => setSource("")}
                >
                  <X size={14} />
                </IconButton>
              ) : null}
              <IconButton
                type="button"
                aria-label="Paste from clipboard"
                title="Paste from clipboard"
                className="!h-7 !w-7"
                disabled={importing}
                onClick={() => void pasteSource()}
              >
                <ClipboardPaste size={14} />
              </IconButton>
            </div>
          </div>
          {!source.trim() ? (
            <div className="mt-2 flex flex-wrap items-center gap-1.5">
              <span className="text-[11px]" style={{ color: "var(--muted)" }}>
                Try:
              </span>
              {EXAMPLES.map((example) => (
                <button
                  key={example.label}
                  type="button"
                  disabled={importing}
                  onClick={() => applyExample(example)}
                  className="rounded-full border px-2.5 py-1 text-[11px] font-semibold transition-colors hover:bg-[var(--surface-3)] disabled:opacity-50"
                  style={{
                    borderColor: "var(--border)",
                    background: "var(--surface-2)",
                    color: "var(--text-soft)",
                  }}
                >
                  {example.label}
                </button>
              ))}
            </div>
          ) : provider === "auto" && detected === "path" && !allowLocalImport ? (
            <div
              className="mt-2 flex items-start gap-1.5 text-[11px]"
              style={{ color: "var(--warn)" }}
            >
              <AlertCircle size={13} className="mt-0.5 shrink-0" />
              <span>
                Server path import is disabled. Use a URL, archive upload, or a
                supported dataset provider.
              </span>
            </div>
          ) : null}
        </section>

        {/* Credentials */}
        {credProfile ? (
          <section
            className="rounded-xl border p-3"
            style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="flex items-center gap-2">
                <ShieldCheck
                  size={15}
                  style={{
                    color: configured
                      ? "var(--ok)"
                      : needsToken
                        ? "var(--warn)"
                        : "var(--muted)",
                  }}
                />
                <span
                  className="text-[13px] font-semibold"
                  style={{ color: "var(--text)" }}
                >
                  {CREDENTIAL_TITLES[effective]} credentials
                </span>
              </span>
              <Badge
                tone={configured ? "ok" : needsToken ? "warn" : "info"}
              >
                {configured ? "Configured" : needsToken ? "Token needed" : "Optional"}
              </Badge>
            </div>
            <div
              className="mt-1 text-[11.5px] leading-relaxed"
              style={{ color: "var(--muted)" }}
            >
              {configured
                ? "Using saved or environment credentials on the server. Enter a token below to override them for this import."
                : needsToken
                  ? `${CREDENTIAL_TITLES[effective]} requires an API token. It is only sent to the server for this import.`
                  : "Public datasets work without a token. Add one for private or gated datasets."}
            </div>

            {!showCredentialForm ? (
              <button
                type="button"
                onClick={() => setShowToken(true)}
                disabled={importing}
                className="mt-2 text-[11.5px] font-semibold underline underline-offset-2 disabled:opacity-50"
                style={{ color: "var(--accent)" }}
              >
                Use a different token
              </button>
            ) : (
              <div className="mt-3 flex flex-col gap-2.5">
                {effective === "kaggle" ? (
                  <MiniField label="Username" htmlFor="dataset-kaggle-username">
                    <TextInput
                      id="dataset-kaggle-username"
                      value={username}
                      onChange={(event) => setUsername(event.target.value)}
                      placeholder="needed for API key auth"
                      autoComplete="username"
                      className="!py-2 text-[12.5px]"
                      disabled={importing}
                    />
                  </MiniField>
                ) : null}
                <MiniField
                  label={
                    effective === "kaggle"
                      ? "API key or bearer token"
                      : effective === "huggingface"
                        ? "Access token"
                        : "API key"
                  }
                  htmlFor="dataset-provider-token"
                >
                  <TextInput
                    id="dataset-provider-token"
                    type="password"
                    value={token}
                    onChange={(event) => setToken(event.target.value)}
                    placeholder={
                      configured
                        ? "Enter a token to override saved credentials"
                        : effective === "kaggle"
                          ? "Kaggle API key or KGAT_… token"
                          : effective === "huggingface"
                            ? "hf_… (optional for public datasets)"
                            : "Roboflow private API key"
                    }
                    autoComplete="new-password"
                    className="!py-2 text-[12.5px]"
                    disabled={importing}
                  />
                </MiniField>
                {token.trim() ? (
                  <label
                    className="flex cursor-pointer items-start gap-2 text-[11.5px]"
                    style={{ color: "var(--text-soft)" }}
                  >
                    <input
                      type="checkbox"
                      checked={saveCredentials}
                      onChange={(event) => setSaveCredentials(event.target.checked)}
                      disabled={importing}
                      className="mt-0.5"
                      style={{ accentColor: "var(--accent)" }}
                    />
                    <span>
                      Save token on the server for future imports{" "}
                      <span style={{ color: "var(--muted)" }}>
                        (stored locally in .web_data, never returned unmasked)
                      </span>
                    </span>
                  </label>
                ) : null}
                <div className="flex flex-wrap items-center gap-3">
                  {configured ? (
                    <button
                      type="button"
                      onClick={() => {
                        setShowToken(false);
                        setToken("");
                        setUsername("");
                        setSaveCredentials(false);
                      }}
                      disabled={importing}
                      className="text-[11.5px] font-semibold underline underline-offset-2 disabled:opacity-50"
                      style={{ color: "var(--muted)" }}
                    >
                      Keep using server credentials
                    </button>
                  ) : null}
                  <details className="group text-[11.5px]">
                    <summary
                      className="cursor-pointer list-none font-semibold underline underline-offset-2 [&::-webkit-details-marker]:hidden"
                      style={{ color: "var(--muted)" }}
                    >
                      Where do I find this?
                    </summary>
                    <p
                      className="mt-1.5 leading-relaxed"
                      style={{ color: "var(--muted)" }}
                    >
                      {CREDENTIAL_HELP[effective]}
                    </p>
                  </details>
                </div>
              </div>
            )}
          </section>
        ) : null}

        {/* Provider options */}
        {effective === "kaggle" ||
        effective === "huggingface" ||
        effective === "roboflow" ||
        effective === "path" ? (
          <details
            className="group rounded-xl border"
            style={{ borderColor: "var(--border)", background: "var(--surface)" }}
          >
            <summary
              className="flex cursor-pointer list-none items-center justify-between gap-2 px-3 py-2.5 text-xs font-semibold [&::-webkit-details-marker]:hidden"
              style={{ color: "var(--text-soft)" }}
            >
              <span className="flex items-center gap-2">
                <Settings2 size={14} style={{ color: "var(--muted)" }} />
                Advanced options
              </span>
              <ChevronDown
                size={15}
                className="transition-transform group-open:rotate-180"
                style={{ color: "var(--muted)" }}
              />
            </summary>
            <div
              className="grid grid-cols-2 gap-3 border-t px-3 py-3"
              style={{ borderColor: "var(--border)" }}
            >
              {effective === "kaggle" ? (
                <MiniField
                  label="Version (optional)"
                  htmlFor="dataset-kaggle-version"
                  error={
                    submitted && !versionValid
                      ? "Version must be a whole number."
                      : undefined
                  }
                  hint={!versionValid ? undefined : "Defaults to the latest version"}
                >
                  <TextInput
                    id="dataset-kaggle-version"
                    value={version}
                    onChange={(event) => setVersion(event.target.value)}
                    placeholder="latest"
                    inputMode="numeric"
                    className="!py-2 text-[12.5px]"
                    disabled={importing}
                  />
                </MiniField>
              ) : null}

              {effective === "roboflow" ? (
                <>
                  <MiniField
                    label="Version (optional)"
                    htmlFor="dataset-roboflow-version"
                    error={
                      submitted && !versionValid
                        ? "Version must be a whole number."
                        : undefined
                    }
                  >
                    <TextInput
                      id="dataset-roboflow-version"
                      value={version}
                      onChange={(event) => setVersion(event.target.value)}
                      placeholder="latest"
                      inputMode="numeric"
                      className="!py-2 text-[12.5px]"
                      disabled={importing}
                    />
                  </MiniField>
                  <MiniField label="Export format" htmlFor="dataset-roboflow-format">
                    <Select
                      id="dataset-roboflow-format"
                      value={format}
                      onChange={(event) => setFormat(event.target.value)}
                      className="!py-2 text-[12.5px]"
                      disabled={importing}
                    >
                      {roboflowFormats.map((option) => (
                        <option key={option} value={option}>
                          {option}
                        </option>
                      ))}
                    </Select>
                  </MiniField>
                </>
              ) : null}

              {effective === "huggingface" ? (
                <>
                  <MiniField label="Revision" htmlFor="dataset-hf-revision">
                    <TextInput
                      id="dataset-hf-revision"
                      value={revision}
                      onChange={(event) => setRevision(event.target.value)}
                      placeholder="main"
                      className="!py-2 text-[12.5px]"
                      disabled={importing}
                    />
                  </MiniField>
                  <MiniField label="Subfolder or file" htmlFor="dataset-hf-subpath">
                    <TextInput
                      id="dataset-hf-subpath"
                      value={subpath}
                      onChange={(event) => setSubpath(event.target.value)}
                      placeholder="optional path"
                      className="!py-2 text-[12.5px]"
                      disabled={importing}
                    />
                  </MiniField>
                </>
              ) : null}

              {effective === "path" ? (
                <div className="col-span-2">
                  <Toggle
                    checked={recursive}
                    onChange={setRecursive}
                    label="Include subfolders"
                    hint="Walk nested folders under the server path."
                  />
                </div>
              ) : null}
            </div>
          </details>
        ) : null}

        {/* Import limits & queue */}
        <section className="flex flex-col gap-3">
          <MiniField
            label="Limit images (optional)"
            htmlFor="dataset-import-limit"
            error={limitError || undefined}
            hint={`Leave blank to import up to ${maxLimit} images.`}
          >
            <TextInput
              id="dataset-import-limit"
              type="number"
              min={1}
              max={maxLimit}
              step={1}
              value={maxItems}
              onChange={(event) => setMaxItems(event.target.value)}
              placeholder={`Up to ${maxLimit}`}
              inputMode="numeric"
              className="!py-2 text-[12.5px]"
              disabled={importing}
            />
          </MiniField>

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
              Images are validated, deduplicated against the library, and added
              for selection.
              {maxImportMb ? ` Up to ${maxImportMb} MB per import.` : ""}
              {effective === "path" && !allowLocalImport
                ? " Server path import is disabled."
                : ""}
            </span>
          </div>

          <div
            className="rounded-xl border px-3 py-3"
            style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
          >
            <Toggle
              checked={queueAfter}
              onChange={setQueueAfter}
              label="Start a batch after import"
              hint={
                queueAfter
                  ? "Imported images are selected and queued for processing automatically."
                  : "Nothing runs automatically — review the imported images first."
              }
            />
          </div>
        </section>

        <Button
          type="submit"
          loading={importing}
          disabled={!canSubmit}
          className="!w-full !py-2.5 text-[13px]"
        >
          {importing ? "Importing…" : "Import dataset"}
        </Button>

        {importing ? (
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
              <span className="min-w-0 truncate">
                Importing from {PROVIDER_LABELS[effective] || "source"}…
              </span>
              <span
                className="ml-auto shrink-0 font-mono text-xs"
                style={{ color: "var(--muted)" }}
              >
                {formatElapsed(elapsed)}
              </span>
            </div>
            <div className="mt-1 text-[11.5px] leading-relaxed" style={{ color: "var(--muted)" }}>
              Downloading, validating and preparing thumbnails. Large datasets and
              archives can take a few minutes; keep this panel open to see the result.
            </div>
            <div
              className="mt-2 h-1 overflow-hidden rounded-full"
              style={{ background: "var(--surface-3)" }}
            >
              <div
                className="h-full w-1/3 animate-pulse rounded-full"
                style={{ background: "var(--accent)" }}
              />
            </div>
          </div>
        ) : null}

        {importNote && !importing ? <ImportResultCard note={importNote} /> : null}
      </form>
    </Drawer>
  );
}
