import { useMemo, useRef, useState, type ReactNode } from "react";
import {
  CheckCircle2,
  ChevronRight,
  Database,
  FolderOpen,
  ImagePlus,
  Loader2,
  Trash2,
  UploadCloud,
} from "lucide-react";
import type {
  DatasetProvidersMeta,
  UploadItem,
} from "../lib/types";
import { withToken } from "../lib/api";
import { cx } from "../lib/format";
import { Badge, Button, EmptyState, IconButton } from "./ui";
import {
  DatasetImportDrawer,
  type DatasetImportInput,
  type ImportNote,
} from "./DatasetImportDrawer";

export type { DatasetImportInput, ImportNote };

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

function sourceTypeOf(item: UploadItem): string {
  const source = item.source;
  if (source && typeof source === "object" && typeof source.type === "string") {
    return source.type;
  }
  return "";
}

function originLabel(item: UploadItem): string {
  switch (sourceTypeOf(item)) {
    case "kaggle":
      return "Kaggle";
    case "huggingface":
      return "Hugging Face";
    case "roboflow":
      return "Roboflow";
    case "url":
      return "URL import";
    case "path":
      return "Server path";
    case "archive":
      return "Archive";
    default:
      return "";
  }
}

function isImported(item: UploadItem): boolean {
  const type = sourceTypeOf(item);
  return Boolean(type && type !== "upload");
}

function noteColor(note: ImportNote): string {
  return note.tone === "danger"
    ? "var(--danger)"
    : note.tone === "warn"
      ? "var(--warn)"
      : "var(--ok)";
}

export function ImageGallery({
  items,
  selected,
  onToggle,
  onSelectAll,
  onClearSelection,
  onUpload,
  onDelete,
  uploading,
  maxImages,
  onImport,
  importing = false,
  importNote = null,
  maxImportMb,
  maxImportFiles = 200,
  allowLocalImport = true,
  providerMeta = null,
}: {
  items: UploadItem[];
  selected: Set<string>;
  onToggle: (id: string) => void;
  onSelectAll?: () => void;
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
  maxImportFiles?: number;
  allowLocalImport?: boolean;
  providerMeta?: DatasetProvidersMeta | null;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const folderRef = useRef<HTMLInputElement>(null);
  const [dragOver, setDragOver] = useState(false);
  const [importOpen, setImportOpen] = useState(false);
  const [sourceFilter, setSourceFilter] = useState<"all" | "imported">("all");

  const importedCount = useMemo(
    () => items.filter(isImported).length,
    [items],
  );
  const uploadedCount = items.length - importedCount;
  const mixedLibrary = importedCount > 0 && uploadedCount > 0;
  const visibleItems =
    mixedLibrary && sourceFilter === "imported"
      ? items.filter(isImported)
      : items;

  const handleFiles = (files: FileList | File[] | null) => {
    const list = files ? Array.from(files) : [];
    if (!list.length) return;
    onUpload(list);
  };

  const filterChip = (
    value: "all" | "imported",
    label: string,
    count: number,
  ): ReactNode => {
    const active = sourceFilter === value;
    return (
      <button
        key={value}
        type="button"
        aria-pressed={active}
        onClick={() => setSourceFilter(value)}
        className="rounded-full border px-2.5 py-1 text-[11px] font-semibold transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2"
        style={{
          outlineColor: "var(--accent)",
          borderColor: active ? "var(--accent)" : "var(--border)",
          background: active
            ? "color-mix(in srgb, var(--accent) 14%, transparent)"
            : "var(--surface-2)",
          color: active ? "var(--accent)" : "var(--muted)",
        }}
      >
        {label} {count}
      </button>
    );
  };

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
        <button
          type="button"
          onClick={() => setImportOpen(true)}
          className="flex w-full items-center justify-between gap-3 rounded-xl border px-3 py-2.5 text-left transition-colors hover:bg-[var(--surface-3)] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2"
          style={{
            outlineColor: "var(--accent)",
            borderColor: "var(--border)",
            background: "var(--surface-2)",
          }}
          aria-haspopup="dialog"
        >
          <span className="flex min-w-0 items-center gap-2.5">
            <span
              className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg"
              style={{
                background: "color-mix(in srgb, var(--accent) 12%, transparent)",
                color: "var(--accent)",
              }}
            >
              {importing ? (
                <Loader2 size={15} className="animate-spin" />
              ) : (
                <Database size={15} />
              )}
            </span>
            <span className="min-w-0">
              <span
                className="block text-[13px] font-semibold"
                style={{ color: "var(--text)" }}
              >
                {importing ? "Importing dataset…" : "Import dataset"}
              </span>
              <span
                className="block truncate text-[11px]"
                style={{ color: "var(--muted)" }}
              >
                Kaggle · Hugging Face · Roboflow · URL · server path
              </span>
            </span>
          </span>
          <ChevronRight size={16} style={{ color: "var(--muted)" }} />
        </button>
      ) : null}

      {importNote && !importOpen ? (
        <div
          role="status"
          aria-live="polite"
          className="flex items-start justify-between gap-2 rounded-xl border px-3 py-2.5 text-[11.5px]"
          style={{
            borderColor: `color-mix(in srgb, ${noteColor(importNote)} 35%, var(--border))`,
            background: `color-mix(in srgb, ${noteColor(importNote)} 8%, transparent)`,
            color: "var(--text-soft)",
          }}
        >
          <span className="min-w-0 break-words">{importNote.text}</span>
          <button
            type="button"
            onClick={() => setImportOpen(true)}
            className="shrink-0 font-semibold underline underline-offset-2"
            style={{ color: noteColor(importNote) }}
          >
            Details
          </button>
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
          {onSelectAll && items.length > 0 && selected.size < items.length ? (
            <button
              type="button"
              onClick={onSelectAll}
              className="text-[11px] font-semibold underline underline-offset-2"
              style={{ color: "var(--accent)" }}
            >
              Select all
            </button>
          ) : null}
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

      {mixedLibrary ? (
        <div className="flex flex-wrap items-center gap-1.5">
          {filterChip("all", "All", items.length)}
          {filterChip("imported", "Imported", importedCount)}
        </div>
      ) : null}

      {visibleItems.length ? (
        <div className="scroll-thin grid max-h-[300px] grid-cols-2 gap-2 overflow-auto pr-1 sm:grid-cols-3">
          {visibleItems.map((item) => {
            const active = selected.has(item.id);
            const origin = originLabel(item);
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
                  className="absolute inset-x-0 bottom-0 px-2 py-1"
                  style={{ background: "rgba(10,8,6,0.72)", color: "#f6eee3" }}
                >
                  <div className="truncate text-[10px] font-semibold" title={item.name}>
                    {item.name}
                  </div>
                  {origin ? (
                    <div
                      className="truncate text-[9px] font-semibold uppercase tracking-wide"
                      style={{ color: "rgba(246,238,227,0.72)" }}
                    >
                      {origin}
                    </div>
                  ) : null}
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

      {onImport ? (
        <DatasetImportDrawer
          open={importOpen}
          onClose={() => setImportOpen(false)}
          onImport={onImport}
          importing={importing}
          importNote={importNote}
          providerMeta={providerMeta}
          maxImportMb={maxImportMb}
          maxImportFiles={maxImportFiles}
          allowLocalImport={allowLocalImport}
        />
      ) : null}
    </div>
  );
}
