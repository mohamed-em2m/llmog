import { useRef, useState, type FormEvent } from "react";
import {
  CheckCircle2,
  FolderOpen,
  ImagePlus,
  Loader2,
  Trash2,
  UploadCloud,
} from "lucide-react";
import type { UploadItem } from "../lib/types";
import { withToken } from "../lib/api";
import { cx } from "../lib/format";
import { Badge, Button, EmptyState, IconButton, TextInput } from "./ui";

interface ImportNote {
  tone: "ok" | "warn" | "danger";
  text: string;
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
}: {
  items: UploadItem[];
  selected: Set<string>;
  onToggle: (id: string) => void;
  onClearSelection?: () => void;
  onUpload: (files: File[]) => void;
  onDelete: (id: string) => void;
  uploading: boolean;
  maxImages: number;
  onImport?: (source: string, options: { queue: boolean }) => void | Promise<void>;
  importing?: boolean;
  importNote?: ImportNote | null;
  maxImportMb?: number;
  allowLocalImport?: boolean;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const folderRef = useRef<HTMLInputElement>(null);
  const [dragOver, setDragOver] = useState(false);
  const [source, setSource] = useState("");
  const [queueAfter, setQueueAfter] = useState(true);

  const handleFiles = (files: FileList | File[] | null) => {
    const list = files ? Array.from(files) : [];
    if (!list.length) return;
    onUpload(list);
  };

  const submitImport = (event: FormEvent) => {
    event.preventDefault();
    const trimmed = source.trim();
    if (!trimmed || importing || !onImport) return;
    void Promise.resolve(onImport(trimmed, { queue: queueAfter })).then(() => {
      setSource("");
    });
  };

  const noteTone =
    importNote?.tone === "danger"
      ? "var(--danger)"
      : importNote?.tone === "warn"
        ? "var(--warn)"
        : "var(--ok)";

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
              Import from server path or URL
            </span>
            <span className="text-[10px] font-medium" style={{ color: "var(--muted)" }}>
              optional
            </span>
          </summary>
          <form
            className="flex flex-col gap-2.5 border-t px-3 py-3"
            style={{ borderColor: "var(--border)" }}
            onSubmit={submitImport}
          >
            <div className="flex gap-2">
              <TextInput
                value={source}
                onChange={(e) => setSource(e.target.value)}
                placeholder="https://… or /data/dataset"
                aria-label="Dataset path or URL"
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
            <div className="text-[11px] leading-relaxed" style={{ color: "var(--muted)" }}>
              Direct image/archive links, JSON manifests and{" "}
              {allowLocalImport
                ? "allowlisted server folders"
                : "server paths (disabled by config)"}
              .{" "}
              {maxImportMb ? `Up to ${maxImportMb} MB per import.` : ""}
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
