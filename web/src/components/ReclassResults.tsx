import { AlertCircle, FileText, ListChecks } from "lucide-react";
import type { BatchRun, ReclassStats } from "../lib/types";
import { Badge, Collapsible, ProgressBar } from "./ui";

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
  tone,
}: {
  label: string;
  value: string | number;
  hint?: string;
  tone?: "danger" | "warn";
}) {
  return (
    <div
      className="panel-flat px-3 py-2.5"
      style={
        tone
          ? {
              borderColor: `color-mix(in srgb, var(--${tone}) 35%, var(--border))`,
            }
          : undefined
      }
    >
      <div className="label mb-0">{label}</div>
      <div
        className="mt-0.5 text-xl font-extrabold tabular-nums"
        style={{
          color:
            tone === "danger" && Number(value) > 0
              ? "var(--danger-fg)"
              : tone === "warn" && Number(value) > 0
                ? "var(--warn-fg)"
                : "var(--text)",
        }}
      >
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

function CounterRow({ label, value, danger }: { label: string; value: number; danger?: boolean }) {
  return (
    <div className="flex items-center justify-between gap-2 text-[11px]">
      <span className="truncate" style={{ color: danger && value > 0 ? "var(--danger-fg)" : "var(--muted)" }}>
        {label}
      </span>
      <span
        className="font-bold tabular-nums"
        style={{ color: danger && value > 0 ? "var(--danger-fg)" : "var(--text)" }}
      >
        {value}
      </span>
    </div>
  );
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

  const num = (key: keyof ReclassStats) => Number(stats[key] || 0);
  const qualityTotal = num("boxes_low_confidence") + num("boxes_dropped_none");
  const filteredTotal =
    num("boxes_skipped_small") + num("boxes_dropped_small") + num("images_skipped_all_small");
  const failureTotal =
    num("images_failed_read") +
    num("images_failed_server") +
    num("images_failed_unclassified") +
    num("boxes_model_call_failed") +
    num("boxes_bad_response") +
    num("boxes_malformed_line") +
    num("boxes_empty_crop");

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

      <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
        <div className="panel-flat p-3">
          <div className="flex items-center justify-between">
            <div className="label mb-0">Processed</div>
            <span className="text-[10px] tabular-nums" style={{ color: "var(--muted)" }}>
              {formatElapsed(stats.elapsed_s)}
            </span>
          </div>
          <div className="mt-1 flex items-baseline gap-1">
            <span className="text-xl font-extrabold tabular-nums">{done}</span>
            <span className="text-xs font-semibold tabular-nums" style={{ color: "var(--muted)" }}>
              / {total}
            </span>
          </div>
          <div className="mt-1 text-[10.5px]" style={{ color: "var(--muted)" }}>
            {total ? `${pct}% complete` : "Awaiting dataset"}
          </div>
        </div>
        <div className="panel-flat p-3">
          <div className="label mb-0">Classified boxes</div>
          <div className="mt-1 text-xl font-extrabold tabular-nums">
            {num("boxes_classified")}
          </div>
          <div className="mt-1 text-[10.5px]" style={{ color: "var(--muted)" }}>
            {num("boxes_seen")} seen · {newClasses.length} new class{newClasses.length === 1 ? "" : "es"}
          </div>
        </div>
        <div className="panel-flat p-3">
          <div className="label mb-0">Filtered / skipped</div>
          <div className="mt-1 text-xl font-extrabold tabular-nums">{filteredTotal}</div>
          <div className="mt-1 text-[10.5px]" style={{ color: "var(--muted)" }}>
            {num("boxes_low_confidence")} low-conf · {skipped} all-small
          </div>
        </div>
        <div
          className="panel-flat p-3"
          style={
            failureTotal
              ? { borderColor: "color-mix(in srgb, var(--danger) 35%, var(--border))" }
              : undefined
          }
        >
          <div className="label mb-0">Failures</div>
          <div
            className="mt-1 text-xl font-extrabold tabular-nums"
            style={{ color: failureTotal ? "var(--danger-fg)" : "var(--text)" }}
          >
            {failureTotal}
          </div>
          <div className="mt-1 text-[10.5px]" style={{ color: "var(--muted)" }}>
            {failed} image failure{failed === 1 ? "" : "s"}
            {qualityTotal ? ` · ${qualityTotal} quality notes` : ""}
          </div>
        </div>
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

      <div className="grid gap-2 sm:grid-cols-2">
        <div className="rounded-xl border p-3" style={{ borderColor: "var(--border)" }}>
          <div className="flex items-center gap-1.5 text-xs font-bold" style={{ color: "var(--text)" }}>
            <ListChecks size={14} style={{ color: "var(--accent)" }} /> Quality
          </div>
          <div className="mt-2 flex flex-col gap-1.5">
            <CounterRow label="Boxes classified" value={num("boxes_classified")} />
            <CounterRow label="Low confidence" value={num("boxes_low_confidence")} />
            <CounterRow label="Dropped none-like" value={num("boxes_dropped_none")} />
          </div>
        </div>
        <div className="rounded-xl border p-3" style={{ borderColor: "var(--border)" }}>
          <div className="flex items-center gap-1.5 text-xs font-bold" style={{ color: "var(--text)" }}>
            <ListChecks size={14} style={{ color: "var(--accent)" }} /> Small-box filter
          </div>
          <div className="mt-2 flex flex-col gap-1.5">
            <CounterRow label="Skipped small (kept label)" value={num("boxes_skipped_small")} />
            <CounterRow label="Kept small boxes" value={num("boxes_kept_small")} />
            <CounterRow label="Dropped small boxes" value={num("boxes_dropped_small")} />
            <CounterRow label="All-small images skipped" value={num("images_skipped_all_small")} />
          </div>
        </div>
      </div>

      <Collapsible
        title="Detailed counters"
        subtitle={`All ${STAT_ROWS.length} live counters · elapsed ${formatElapsed(stats.elapsed_s)}`}
        right={
          failureTotal ? (
            <Badge tone="danger">{failureTotal} failure{failureTotal === 1 ? "" : "s"}</Badge>
          ) : undefined
        }
      >
        <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 sm:grid-cols-3">
          {STAT_ROWS.map((row) => {
            const value = num(row.key);
            const isFailure =
              row.key === "images_failed_read" ||
              row.key === "images_failed_server" ||
              row.key === "images_failed_unclassified" ||
              row.key === "boxes_model_call_failed" ||
              row.key === "boxes_bad_response" ||
              row.key === "boxes_malformed_line" ||
              row.key === "boxes_empty_crop";
            return (
              <CounterRow
                key={row.key}
                label={row.label}
                value={value}
                danger={isFailure && value > 0}
              />
            );
          })}
        </div>
      </Collapsible>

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
          <summary className="cursor-pointer text-xs font-bold" style={{ color: "var(--text)" }}>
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
