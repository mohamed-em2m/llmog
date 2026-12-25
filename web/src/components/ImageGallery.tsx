import { useRef, useState } from "react";
import { CheckCircle2, ImagePlus, Loader2, Trash2, UploadCloud } from "lucide-react";
import type { UploadItem } from "../lib/types";
import { withToken } from "../lib/api";
import { cx } from "../lib/format";
import { Badge, Button, EmptyState, IconButton } from "./ui";

export function ImageGallery({
  items,
  selected,
  onToggle,
  onClearSelection,
  onUpload,
  onDelete,
  uploading,
  maxImages,
}: {
  items: UploadItem[];
  selected: Set<string>;
  onToggle: (id: string) => void;
  onClearSelection?: () => void;
  onUpload: (files: File[]) => void;
  onDelete: (id: string) => void;
  uploading: boolean;
  maxImages: number;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragOver, setDragOver] = useState(false);

  const handleFiles = (files: FileList | null) => {
    if (!files?.length) return;
    onUpload(Array.from(files));
  };

  return (
    <div className="flex flex-col gap-3">
      <div
        className={cx(
          "flex flex-col items-center justify-center gap-2 rounded-xl border-2 border-dashed px-4 py-6 text-center transition-colors",
        )}
        style={{
          borderColor: dragOver ? "var(--accent)" : "var(--border-strong)",
          background: dragOver ? "color-mix(in srgb, var(--accent) 8%, transparent)" : "var(--surface-2)",
        }}
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          handleFiles(e.dataTransfer.files);
        }}
      >
        {uploading ? (
          <Loader2 size={22} className="animate-spin" style={{ color: "var(--accent)" }} />
        ) : (
          <UploadCloud size={22} style={{ color: "var(--accent)" }} />
        )}
        <div className="text-xs font-semibold" style={{ color: "var(--text)" }}>
          {uploading ? "Uploading…" : "Drop images here or choose files"}
        </div>
        <div className="text-[11px]" style={{ color: "var(--muted)" }}>
          Up to {maxImages} images per batch · JPEG, PNG, WebP, BMP, TIFF
        </div>
        <Button
          variant="ghost"
          onClick={() => inputRef.current?.click()}
          className="!px-3 !py-1.5 text-xs"
          disabled={uploading}
        >
          <ImagePlus size={14} /> Browse
        </Button>
        <input
          ref={inputRef}
          type="file"
          multiple
          accept="image/*"
          className="hidden"
          onChange={(e) => {
            handleFiles(e.target.files);
            e.target.value = "";
          }}
        />
      </div>

      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-bold uppercase tracking-wide" style={{ color: "var(--muted)" }}>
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
                  boxShadow: active ? "0 0 0 2px color-mix(in srgb, var(--accent) 35%, transparent)" : undefined,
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
