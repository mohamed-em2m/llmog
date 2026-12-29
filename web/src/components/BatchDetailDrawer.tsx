import { useEffect, useRef } from "react";
import {
  ChevronLeft,
  ChevronRight,
  Copy,
  MoreHorizontal,
  ScanEye,
} from "lucide-react";
import type { ImageDetail } from "../lib/types";
import { batchImageUrl, withToken } from "../lib/api";
import { DetectionViewer } from "./DetectionViewer";
import { Badge, Button, Drawer, IconButton, Segmented, Spinner, Toggle } from "./ui";

function OverflowMenu({
  items,
}: {
  items: { label: string; icon?: React.ReactNode; onClick: () => void; disabled?: boolean }[];
}) {
  const ref = useRef<HTMLDetailsElement>(null);
  return (
    <details ref={ref} className="relative">
      <summary
        className="flex h-8 w-8 cursor-pointer list-none items-center justify-center rounded-lg border transition-colors [&::-webkit-details-marker]:hidden hover:bg-[var(--surface-3)]"
        style={{ borderColor: "var(--border)", background: "var(--surface-2)", color: "var(--text)" }}
        aria-label="More actions"
        title="More actions"
      >
        <MoreHorizontal size={15} />
      </summary>
      <div
        className="absolute right-0 top-10 z-20 w-52 overflow-hidden rounded-xl border p-1 shadow-lg"
        style={{ borderColor: "var(--border)", background: "var(--surface)" }}
      >
        {items.map((item) => (
          <button
            key={item.label}
            type="button"
            disabled={item.disabled}
            onClick={() => {
              ref.current?.removeAttribute("open");
              item.onClick();
            }}
            className="flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-left text-xs font-semibold transition-colors hover:bg-[var(--surface-3)] disabled:cursor-not-allowed disabled:opacity-40"
            style={{ color: "var(--text)" }}
          >
            {item.icon}
            {item.label}
          </button>
        ))}
      </div>
    </details>
  );
}

export function BatchDetailDrawer({
  open,
  detail,
  loading,
  runId,
  roundSel,
  onRoundChange,
  showGrid,
  onShowGridChange,
  onClose,
  onPrev,
  onNext,
  position,
  copyDetectionsJson,
  copyRawOutput,
}: {
  open: boolean;
  detail: ImageDetail | null;
  loading: boolean;
  runId?: string;
  roundSel: string;
  onRoundChange: (round: string) => void;
  showGrid: boolean;
  onShowGridChange: (value: boolean) => void;
  onClose: () => void;
  onPrev: () => void;
  onNext: () => void;
  position: { index: number; total: number } | null;
  copyDetectionsJson: () => void;
  copyRawOutput: () => void;
}) {
  const selectedRoundInfo =
    detail?.rounds.find((r) => r.round === detail.selected_round) ?? null;
  const canPrev = !!position && position.index > 0;
  const canNext = !!position && position.index < position.total - 1;

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || target?.isContentEditable) {
        return;
      }
      if (e.key === "ArrowLeft" && canPrev) {
        e.preventDefault();
        onPrev();
      } else if (e.key === "ArrowRight" && canNext) {
        e.preventDefault();
        onNext();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, canPrev, canNext, onPrev, onNext]);

  return (
    <Drawer
      open={open && !!detail}
      onClose={onClose}
      title={
        <span className="flex items-center gap-2">
          <ScanEye size={16} style={{ color: "var(--accent)" }} />
          <span className="truncate">{detail?.stem}</span>
          {detail?.status?.state === "done" ? <Badge tone="ok">Done</Badge> : null}
        </span>
      }
      actions={
        <>
          <Button
            variant="ghost"
            className="!px-2 !py-1.5 text-xs"
            onClick={onPrev}
            disabled={!canPrev}
            title="Previous image (←)"
            aria-label="Previous image"
          >
            <ChevronLeft size={14} />
          </Button>
          <Button
            variant="ghost"
            className="!px-2 !py-1.5 text-xs"
            onClick={onNext}
            disabled={!canNext}
            title="Next image (→)"
            aria-label="Next image"
          >
            <ChevronRight size={14} />
          </Button>
          {detail ? (
            <OverflowMenu
              items={[
                {
                  label: "Copy detections JSON",
                  icon: <Copy size={13} />,
                  onClick: copyDetectionsJson,
                  disabled: !selectedRoundInfo,
                },
                {
                  label: "Copy raw output",
                  icon: <Copy size={13} />,
                  onClick: copyRawOutput,
                  disabled: !selectedRoundInfo?.raw_text,
                },
              ]}
            />
          ) : null}
        </>
      }
      footer={
        <div className="flex w-full flex-wrap items-center justify-between gap-2 text-[11px]" style={{ color: "var(--muted)" }}>
          <span>
            {position
              ? `Image ${position.index + 1} of ${position.total}`
              : "No other images in this run"}
          </span>
          <span className="hidden items-center gap-1.5 sm:flex">
            <kbd className="kbd">←</kbd>
            <kbd className="kbd">→</kbd>
            <span>to move between images</span>
          </span>
        </div>
      }
      wide
    >
      {loading && !detail ? (
        <div className="flex min-h-[240px] items-center justify-center">
          <Spinner label="Loading detection detail…" />
        </div>
      ) : detail ? (
        <div className="flex flex-col gap-4 lg:flex-row" style={{ opacity: loading ? 0.7 : 1 }}>
          <div className="min-w-0 flex-1">
            <DetectionViewer
              imageUrl={
                runId
                  ? withToken(
                      batchImageUrl(runId, detail.stem, {
                        round: roundSel,
                        grid: showGrid,
                      }),
                    )
                  : undefined
              }
              annotations={detail.annotations}
              width={detail.width}
              height={detail.height}
              title="Annotated result"
            />
          </div>
          <div className="flex w-full flex-col gap-3 lg:w-[310px]">
            <div className="grid grid-cols-2 gap-2">
              <div className="panel-flat px-3 py-2">
                <div className="label mb-0">Detections</div>
                <div className="text-lg font-extrabold tabular-nums" style={{ color: "var(--text)" }}>
                  {detail.detections_count}
                </div>
              </div>
              <div className="panel-flat px-3 py-2">
                <div className="label mb-0">Size</div>
                <div className="text-sm font-extrabold tabular-nums" style={{ color: "var(--text)" }}>
                  {detail.width}×{detail.height}
                </div>
              </div>
            </div>

            <div>
              <div className="label">Round</div>
              <Segmented
                value={roundSel}
                onChange={onRoundChange}
                options={[
                  { value: "best", label: "Best" },
                  ...detail.rounds.map((r) => ({
                    value: String(r.round),
                    label: `R${r.round} · ${r.score}`,
                  })),
                ]}
              />
            </div>

            <div
              className="rounded-lg border px-3 py-2"
              style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
            >
              <Toggle
                checked={showGrid}
                onChange={onShowGridChange}
                label="Show coordinate grid"
                hint="Overlay the preprocessing grid on the source image."
              />
            </div>

            <div className="scroll-thin flex max-h-[260px] flex-col gap-2 overflow-auto pr-1">
              {detail.rounds.map((r) => (
                <button
                  key={r.round}
                  type="button"
                  onClick={() => onRoundChange(String(r.round))}
                  className="rounded-lg border px-3 py-2 text-left transition-colors"
                  style={{
                    borderColor:
                      String(r.round) === String(detail.selected_round)
                        ? "color-mix(in srgb, var(--accent) 50%, var(--border))"
                        : "var(--border)",
                    background: "var(--surface-2)",
                  }}
                >
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-bold" style={{ color: "var(--text)" }}>
                      Round {r.round}
                    </span>
                    <Badge tone={r.score >= 8 ? "ok" : r.score >= 5 ? "warn" : "danger"}>
                      {r.score}/10
                    </Badge>
                  </div>
                  <div className="mt-1 text-[11px]" style={{ color: "var(--muted)" }}>
                    {r.detections_count ?? 0} detection(s)
                  </div>
                  {r.feedback ? (
                    <div className="mt-1 line-clamp-4 text-[11px]" style={{ color: "var(--text-soft)" }}>
                      {r.feedback}
                    </div>
                  ) : null}
                </button>
              ))}
              {detail.rounds.length === 0 ? (
                <div className="text-xs" style={{ color: "var(--muted)" }}>
                  No round history recorded.
                </div>
              ) : null}
            </div>

            {selectedRoundInfo ? (
              <details
                className="rounded-lg border px-3 py-2"
                style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
              >
                <summary className="cursor-pointer text-xs font-bold" style={{ color: "var(--text)" }}>
                  Raw diagnostics · round {selectedRoundInfo.round}
                </summary>
                {selectedRoundInfo.parse_error ? (
                  <div
                    className="mt-2 rounded-md px-2 py-1.5 text-[11px]"
                    style={{
                      background: "color-mix(in srgb, var(--danger) 14%, transparent)",
                      color: "var(--text)",
                    }}
                  >
                    <div className="font-bold">Parse error</div>
                    <div className="break-words">{selectedRoundInfo.parse_error}</div>
                  </div>
                ) : null}
                <div className="label mt-2">Detector raw output</div>
                <pre className="code-block scroll-thin mt-1 max-h-32 overflow-auto whitespace-pre-wrap text-[11px]">
                  {selectedRoundInfo.raw_text || "(no raw response recorded)"}
                </pre>
              </details>
            ) : null}

            {selectedRoundInfo ? (
              <details
                className="rounded-lg border px-3 py-2"
                style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
              >
                <summary className="cursor-pointer text-xs font-bold" style={{ color: "var(--text)" }}>
                  Detections JSON · round {selectedRoundInfo.round}
                </summary>
                <pre className="code-block scroll-thin mt-1 max-h-44 overflow-auto whitespace-pre-wrap text-[11px]">
                  {JSON.stringify(selectedRoundInfo.detections || [], null, 2)}
                </pre>
              </details>
            ) : null}
          </div>
        </div>
      ) : null}
    </Drawer>
  );
}
