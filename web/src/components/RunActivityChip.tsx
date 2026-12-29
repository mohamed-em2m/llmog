import { useNavigate } from "react-router-dom";
import { Loader2, Square, Timer } from "lucide-react";
import { useApp } from "../state/AppContext";

/**
 * Compact global indicator for active / queued batch runs. Lives in the app
 * header so long batch jobs stay visible from every page.
 */
export function RunActivityChip() {
  const { activeRun, queuedRuns, cancelRun } = useApp();
  const navigate = useNavigate();

  const job = activeRun || queuedRuns[0] || null;
  if (!job) return null;

  const total = job.total || job.planned || 0;
  const pct = job.status === "running" && total ? Math.min(100, Math.round((job.done / total) * 100)) : 0;
  const go = () => navigate(`/batch?run=${encodeURIComponent(job.id)}`);

  return (
    <div
      className="flex items-center gap-2 rounded-full border pl-2.5 pr-1 py-1 text-[11px] font-semibold"
      style={{
        borderColor: "color-mix(in srgb, var(--accent) 35%, var(--border))",
        background: "var(--surface)",
        color: "var(--text)",
      }}
    >
      <button
        type="button"
        onClick={go}
        title="Open the active batch on the Batch Processing page"
        className="flex items-center gap-2"
        style={{ color: "var(--text)" }}
      >
        {job.status === "running" ? (
          <Loader2 size={13} className="animate-spin" style={{ color: "var(--accent)" }} />
        ) : (
          <Timer size={13} style={{ color: "var(--muted)" }} />
        )}
        <span className="hidden sm:inline">
          {job.status === "running"
            ? `Running · ${job.done}/${total || "…"}`
            : `Queued${queuedRuns.length > 1 ? ` (${queuedRuns.length})` : ""}`}
        </span>
        <span className="sm:hidden">{job.status === "running" ? `${pct}%` : "Queued"}</span>
      </button>
      {job.status === "running" && total ? (
        <span
          className="hidden h-1.5 w-14 overflow-hidden rounded-full md:inline-block"
          style={{ background: "var(--surface-3)" }}
        >
          <span
            className="block h-full rounded-full transition-[width]"
            style={{ width: `${pct}%`, background: "var(--accent)" }}
          />
        </span>
      ) : null}
      <button
        type="button"
        onClick={(e) => {
          e.stopPropagation();
          void cancelRun(job.id);
        }}
        title={job.status === "running" ? "Stop running batch" : "Cancel queued batch"}
        aria-label={job.status === "running" ? "Stop running batch" : "Cancel queued batch"}
        className="flex h-6 w-6 items-center justify-center rounded-full transition-colors hover:bg-[var(--surface-3)]"
        style={{ color: "var(--danger-fg)" }}
      >
        <Square size={11} />
      </button>
    </div>
  );
}
