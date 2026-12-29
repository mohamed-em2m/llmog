import { useMemo, useState } from "react";
import {
  Calculator,
  Copy,
  Download,
  FileJson,
  ListChecks,
} from "lucide-react";
import type { ClassifyResult } from "../lib/types";
import { copyText, downloadUrl } from "../lib/format";
import { useApp } from "../state/AppContext";
import { Badge, Button, CardHeader, EmptyState, Segmented, Textarea } from "./ui";

function Stat({
  label,
  value,
  accent,
  tone,
}: {
  label: string;
  value: number;
  accent?: boolean;
  tone?: "danger";
}) {
  return (
    <div className="panel-flat px-2.5 py-2 text-center">
      <div
        className="text-lg font-extrabold tabular-nums"
        style={{
          color:
            tone === "danger" && value > 0
              ? "var(--danger-fg)"
              : accent
                ? "var(--accent-fg)"
                : "var(--text)",
        }}
      >
        {value}
      </div>
      <div className="text-[10px] font-bold uppercase tracking-wide" style={{ color: "var(--muted)" }}>
        {label}
      </div>
    </div>
  );
}

function saveBlob(content: string, type: string, filename: string) {
  const blob = new Blob([content], { type });
  const url = URL.createObjectURL(blob);
  downloadUrl(url, filename);
  window.setTimeout(() => URL.revokeObjectURL(url), 5000);
}

export function ClassificationResults({
  result,
  confidence,
  title = "Recognition results",
  subtitle,
  showHeader = true,
}: {
  result: ClassifyResult;
  confidence: number;
  title?: string;
  subtitle?: string;
  showHeader?: boolean;
}) {
  const { toast } = useApp();
  const [activeTab, setActiveTab] = useState<"rows" | "yolo">("rows");
  const classCount = useMemo(() => Object.keys(result.class_map || {}).length, [result]);
  const errorCount = result.rows.filter((r) => r.error).length;
  const accepted = result.rows.filter((r) => !r.error && r.confidence >= confidence).length;

  const copyYolo = () =>
    void copyText(result.yolo).then((ok) =>
      toast(ok ? "YOLO labels copied." : "Copy blocked.", ok ? "success" : "error"),
    );

  return (
    <div className="flex min-h-0 flex-col gap-3">
      {showHeader ? (
        <CardHeader
          icon={<ListChecks size={17} />}
          title={title}
          subtitle={subtitle || result.status}
          actions={
            <div className="flex flex-wrap items-center gap-1.5">
              <Badge tone="accent">
                <Calculator size={12} /> {classCount} class{classCount === 1 ? "" : "es"}
              </Badge>
              <Button
                variant="ghost"
                className="!px-2 !py-1 text-xs"
                onClick={() =>
                  saveBlob(JSON.stringify(result, null, 2), "application/json", "classification.json")
                }
              >
                <FileJson size={13} /> JSON
              </Button>
              <Button
                variant="ghost"
                className="!px-2 !py-1 text-xs"
                onClick={() => saveBlob(result.yolo, "text/plain", "labels.txt")}
              >
                <Download size={13} /> YOLO
              </Button>
            </div>
          }
        />
      ) : null}

      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Stat label="Regions" value={result.regions.length} />
        <Stat label="Accepted" value={accepted} />
        <Stat
          label="New"
          value={result.discovered_classes.length}
          accent={result.discovered_classes.length > 0}
        />
        <Stat label="Errors" value={errorCount} tone="danger" />
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2">
        <Segmented
          value={activeTab}
          onChange={(v) => setActiveTab(v)}
          options={[
            { value: "rows", label: `Classes · ${result.rows.length}` },
            { value: "yolo", label: "YOLO labels" },
          ]}
        />
        {activeTab === "yolo" ? (
          <div className="flex items-center gap-1.5">
            <Button variant="ghost" className="!px-2 !py-1 text-xs" onClick={copyYolo}>
              <Copy size={13} /> Copy
            </Button>
            <Button
              variant="ghost"
              className="!px-2 !py-1 text-xs"
              onClick={() => saveBlob(result.yolo, "text/plain", "labels.txt")}
            >
              <Download size={13} /> Download
            </Button>
          </div>
        ) : null}
      </div>

      {activeTab === "rows" ? (
        result.rows.length ? (
          <div className="scroll-thin flex max-h-[360px] flex-col gap-1.5 overflow-auto pr-1">
            {result.rows.map((row) => (
              <div
                key={row.index}
                className="rounded-lg border px-2.5 py-2"
                style={{
                  borderColor: row.error
                    ? "var(--danger)"
                    : row.low_confidence
                      ? "var(--warn)"
                      : "var(--border)",
                  background: "var(--surface-2)",
                }}
              >
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-[10px] font-bold" style={{ color: "var(--muted)" }}>
                    #{row.index}
                  </span>
                  <span className="truncate text-xs font-bold" style={{ color: "var(--text)" }}>
                    {row.class}
                  </span>
                  {row.is_new ? <Badge tone="accent">new</Badge> : null}
                  {row.error ? <Badge tone="danger">error</Badge> : null}
                  {!row.error && row.low_confidence ? <Badge tone="warn">low</Badge> : null}
                  <span
                    className="ml-auto text-[10px] font-bold tabular-nums"
                    style={{ color: "var(--muted)" }}
                  >
                    {row.confidence.toFixed(0)}%
                  </span>
                </div>
                {row.reasoning ? (
                  <div className="mt-1 line-clamp-3 text-[11px]" style={{ color: "var(--muted)" }}>
                    {row.reasoning}
                  </div>
                ) : null}
              </div>
            ))}
          </div>
        ) : (
          <EmptyState
            icon={<ListChecks size={20} />}
            title="No class rows returned"
            description="The classifier returned no per-region rows for this request."
          />
        )
      ) : (
        <Textarea
          readOnly
          rows={14}
          value={result.yolo || "(no labels produced)"}
          className="code"
          onFocus={(e) => e.target.select()}
        />
      )}
    </div>
  );
}
