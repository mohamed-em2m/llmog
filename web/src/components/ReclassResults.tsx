import { AlertCircle, FileText, ListChecks } from "lucide-react";
import type { BatchRun, ReclassStats } from "../lib/types";
import { Badge, ProgressBar } from "./ui";

const STAT_ROWS: { key: keyof ReclassStats; label: string }[] = [
  { key: "boxes_seen", label: "Boxes seen" },
  { key: "boxes_classified", label: "Boxes classified" },
  { key: "boxes_low_confidence", label: "Low confidence" },
  { key: "boxes_dropped_none", label: "Dropped none-like" },
  { key: "boxes_skipped_small", label: "Small boxes skipped" },
  { key: "boxes_kept_small", label: "Small boxes kept" },
  { key: "boxes_dropped_small", label: "Small boxes dropped" },
  { key: "boxes_malformed_line", label: "Malformed lines" },
  { key: "boxes_empty_crop", label: "Empty crops" },
  { key: "boxes_model_call_failed", label: "Model call failures" },
  { key: "boxes_bad_response", label: "Bad responses" },
  { key: "images_failed_read", label: "Read failures" },
  { key: "images_failed_server", label: "Server failures" },
  { key: "images_failed_unclassified", label: "Unclassified images" },
  { key: "images_skipped_all_small", label: "All-small skipped" },
];

function Tile({
  label,
  value,
  hint,
}: {
  label: string;
  value: string | number;
  hint?: string;
}) {
  return (
    <div className="panel-flat px-3 py-2.5">
      <div className="label mb-0">{label}</div>
      <div className="mt-0.5 text-xl font-extrabold tabular-nums" style={{ color: "var(--text)" }}>
        {value}
      </div>
      {hint ? (
        <div className="mt-0.5 truncate text-[10.5px]" style={{ color: "var(--muted)" }} title={hint}>
          {hint}
        </div>
      ) : null}
    </div>
  );
}

function formatElapsed(seconds?: number): string {
  if (!seconds || seconds < 0) return "—";
  if (seconds < 60) return `${Math.round(seconds)}s`;
  const mins = Math.floor(seconds / 60);
  const secs = Math.round(seconds % 60);
  return `${mins}m ${String(secs).padStart(2, "0")}s`;
}

export function ReclassResults({ run }: { run: BatchRun }) {
  const stats = run.stats || ({} as Partial<ReclassStats>);
  const total = run.total || run.planned || 0;
  const done = run.done || 0;
  const pct = total ? Math.round((done / total) * 100) : 0;
  const failed = run.failed || 0;
  const skipped = stats.images_skipped_all_small || 0;
  const active = run.status === "queued" || run.status === "running";
  const newClasses = stats.classes_discovered || [];
  const classEntries = Object.entries(run.class_map || {}).sort((a, b) => a[1] - b[1]);
  const files = run.files || [];
  const filesCount = run.files_count ?? files.length;
  const hiddenFiles = Math.max(0, filesCount - files.length);

  return (
    <div className="flex flex-col gap-4">
      {run.error ? (
        <div
          className="flex items-start gap-2 rounded-xl border px-3 py-2.5 text-xs"
          style={{
            borderColor: "color-mix(in srgb, var(--danger) 35%, var(--border))",
            background: "color-mix(in srgb, var(--danger) 10%, transparent)",
            color: "var(--text-soft)",
          }}
        >
          <AlertCircle size={14} className="mt-0.5 shrink-0" style={{ color: "var(--danger)" }} />
          <span className="break-words">{run.error}</span>
        </div>
      ) : null}

      {active ? (
        <div className="flex flex-col gap-1.5">
          <div className="flex items-center justify-between gap-2 text-[11px]">
            <span style={{ color: "var(--muted)" }}>
              {run.status === "queued" ? run.message || "Waiting in queue…" : run.message}
            </span>
            <span className="font-bold tabular-nums" style={{ color: "var(--text)" }}>
              {total ? `${pct}%` : "—"}
            </span>
          </div>
          <ProgressBar percent={pct} />
        </div>
      ) : null}

      <div className="grid grid-cols-2 gap-2 lg:grid-cols-4">
        <Tile
          label="Images processed"
          value={`${done}/${total}`}
          hint={total ? `${pct}% complete` : "Awaiting dataset"}
        />
        <Tile
          label="Boxes classified"
          value={stats.boxes_classified || 0}
          hint={`${stats.boxes_seen || 0} box(es) seen`}
        />
        <Tile
          label="New classes"
          value={newClasses.length}
          hint={`${classEntries.length} total class(es) in map`}
        />
        <Tile
          label="Failed / skipped"
          value={failed + skipped}
          hint={`${failed} failed · ${skipped} all-small skipped`}
        />
      </div>

      {classEntries.length ? (
        <section>
          <div className="mb-1.5 flex items-center justify-between gap-2">
            <div className="label mb-0">Class map</div>
            <Badge tone="info">{classEntries.length} classes</Badge>
          </div>
          <div className="scroll-thin flex max-h-24 flex-wrap gap-1.5 overflow-auto pr-1">
            {classEntries.map(([name, id]) => (
              <span
                key={`${id}-${name}`}
                className="inline-flex items-center gap-1 rounded-full border px-2 py-0.5 font-mono text-[10.5px]"
                style={{
                  borderColor: "var(--border)",
                  background: "var(--surface-2)",
                  color: "var(--text-soft)",
                }}
              >
                <span style={{ color: "var(--accent)" }}>#{id}</span>
                {name}
              </span>
            ))}
          </div>
        </section>
      ) : null}

      <section className="rounded-xl border p-3" style={{ borderColor: "var(--border)" }}>
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-xs font-bold" style={{ color: "var(--text)" }}>
            <ListChecks size={14} style={{ color: "var(--accent)" }} />
            Live stats
          </div>
          <span className="text-[11px] tabular-nums" style={{ color: "var(--muted)" }}>
            {formatElapsed(stats.elapsed_s)}
          </span>
        </div>
        <div className="mt-2.5 grid grid-cols-2 gap-x-4 gap-y-1.5 sm:grid-cols-3">
          {STAT_ROWS.map((row) => (
            <div key={row.key} className="flex items-center justify-between gap-2 text-[11px]">
              <span className="truncate" style={{ color: "var(--muted)" }}>
                {row.label}
              </span>
              <span className="font-bold tabular-nums" style={{ color: "var(--text)" }}>
                {Number(stats[row.key] || 0)}
              </span>
            </div>
          ))}
        </div>
      </section>

      <section>
        <div className="mb-1.5 flex items-center justify-between gap-2">
          <div className="label mb-0">Relabeled files</div>
          <Badge tone={filesCount ? "accent" : "neutral"}>{filesCount} files</Badge>
        </div>
        {files.length ? (
          <div
            className="scroll-thin max-h-48 overflow-auto rounded-xl border"
            style={{ borderColor: "var(--border)" }}
          >
            {files.map((name) => (
              <div
                key={name}
                className="flex items-center gap-2 border-b px-2.5 py-1.5 text-[11.5px] last:border-b-0"
                style={{ borderColor: "var(--border)", color: "var(--text-soft)" }}
              >
                <FileText size={12} style={{ color: "var(--muted)" }} />
                <span className="truncate font-mono">{name}</span>
              </div>
            ))}
            {hiddenFiles > 0 ? (
              <div className="px-2.5 py-1.5 text-[11px]" style={{ color: "var(--muted)" }}>
                …and {hiddenFiles} more label file(s) in the ZIP.
              </div>
            ) : null}
          </div>
        ) : (
          <div
            className="rounded-xl border px-3 py-4 text-center text-[11.5px]"
            style={{ borderColor: "var(--border)", color: "var(--muted)" }}
          >
            {active
              ? "Relabeled label files will appear here as they are written."
              : "No relabeled label files were written."}
          </div>
        )}
      </section>

      {run.logs ? (
        <details
          className="rounded-xl border px-3 py-2"
          style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
        >
          <summary
            className="cursor-pointer text-xs font-bold"
            style={{ color: "var(--text)" }}
          >
            Run logs
          </summary>
          <pre className="code-block scroll-thin mt-2 max-h-64 overflow-auto whitespace-pre-wrap text-[11px]">
            {run.logs}
          </pre>
        </details>
      ) : null}
    </div>
  );
}
