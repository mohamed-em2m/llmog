import { useState, type ReactNode } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Database,
  FolderOpen,
  RefreshCw,
} from "lucide-react";
import type { YoloDataset } from "../lib/types";
import { validateYoloDataset } from "../lib/api";
import { useApp } from "../state/AppContext";
import { Badge, Button, Card, CardHeader, EmptyState, Field, Select } from "./ui";
import { DatasetImportDrawer } from "./DatasetImportDrawer";

export function DatasetCard({
  title = "Dataset",
  subtitle,
  badges,
  actions,
  children,
}: {
  title?: ReactNode;
  subtitle?: ReactNode;
  badges?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
}) {
  return (
    <Card className="p-4">
      <CardHeader
        icon={<Database size={17} />}
        title={title}
        subtitle={subtitle}
        actions={
          actions ? (
            <div className="flex flex-wrap items-center justify-end gap-1.5">
              {actions}
            </div>
          ) : undefined
        }
      />
      {badges ? (
        <div className="mt-2.5 flex flex-wrap items-center gap-1.5">{badges}</div>
      ) : null}
      <div className="mt-3">{children}</div>
    </Card>
  );
}

const SOURCE_LABELS: Record<string, string> = {
  path: "Server path",
  url: "Direct URL",
  archive: "Archive",
};

export function YoloDatasetCard({
  dataset,
  datasets,
  split,
  onSplitChange,
  onSelectDataset,
  onDatasetImported,
  onDatasetValidated,
  allowLocalImport,
  disabled = false,
}: {
  dataset: YoloDataset | null;
  datasets: YoloDataset[];
  split: string;
  onSplitChange: (split: string) => void;
  onSelectDataset: (id: string) => void;
  onDatasetImported: (dataset: YoloDataset) => void;
  onDatasetValidated: (dataset: YoloDataset) => void;
  allowLocalImport: boolean;
  disabled?: boolean;
}) {
  const { toast } = useApp();
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [validating, setValidating] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runValidate = async () => {
    if (!dataset || validating) return;
    setValidating(true);
    setError(null);
    try {
      const res = await validateYoloDataset(dataset.id);
      onDatasetValidated(res.dataset);
      toast(
        `Dataset validated · ${res.dataset.eligible_images} image(s) across ${res.dataset.splits.length} split(s).`,
        "success",
      );
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Could not validate dataset.";
      setError(message);
      toast(message, "error");
    } finally {
      setValidating(false);
    }
  };

  const headerActions = dataset ? (
    <>
      <Button
        variant="ghost"
        className="!px-2.5 !py-1.5 text-xs"
        disabled={disabled}
        onClick={() => setDrawerOpen(true)}
      >
        <FolderOpen size={13} /> Change dataset
      </Button>
      <Button
        variant="ghost"
        className="!px-2.5 !py-1.5 text-xs"
        loading={validating}
        disabled={disabled || validating}
        onClick={() => void runValidate()}
      >
        <RefreshCw size={13} /> Validate again
      </Button>
    </>
  ) : null;

  const selectedStat =
    dataset && split !== "all"
      ? dataset.splits.find((item) => item.name === split)
      : dataset;

  return (
    <DatasetCard
      subtitle={
        dataset
          ? `${dataset.name} · original source files are never modified`
          : "Import a validated YOLO dataset to reclassify."
      }
      badges={
        dataset ? (
          <>
            <Badge tone="ok">
              <CheckCircle2 size={12} /> Validated
            </Badge>
            <Badge tone="neutral">
              {SOURCE_LABELS[dataset.source_type] || dataset.source_type}
            </Badge>
            <Badge tone="accent">{dataset.eligible_images} image(s)</Badge>
            <Badge tone={dataset.total_boxes ? "info" : "neutral"}>
              {dataset.total_boxes} box(es)
            </Badge>
          </>
        ) : (
          <Badge tone="neutral">Not selected</Badge>
        )
      }
      actions={headerActions}
    >
      {!dataset ? (
        <EmptyState
          icon={<Database size={24} />}
          title="No YOLO dataset yet"
          description="Use a server path, a direct archive URL, or upload a .zip/.tar archive. The server validates data.yaml, class names and matching image/label pairs before accepting it."
          action={
            <Button
              onClick={() => setDrawerOpen(true)}
              className="!px-3 !py-1.5 text-xs"
            >
              <FolderOpen size={14} /> Import YOLO dataset
            </Button>
          }
        />
      ) : (
        <div className="flex flex-col gap-3">
          {datasets.length > 1 ? (
            <Field label="Saved datasets">
              <Select
                value={dataset.id}
                onChange={(event) => onSelectDataset(event.target.value)}
                className="!py-2 text-xs"
              >
                {datasets.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.name} · {item.eligible_images} image(s) ·{" "}
                    {item.splits.length} split(s)
                  </option>
                ))}
              </Select>
            </Field>
          ) : null}

          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            <div className="panel-flat px-2.5 py-2">
              <div className="label mb-0">Eligible images</div>
              <div
                className="text-base font-extrabold tabular-nums"
                style={{ color: "var(--text)" }}
              >
                {dataset.eligible_images}
              </div>
            </div>
            <div className="panel-flat px-2.5 py-2">
              <div className="label mb-0">Boxes</div>
              <div
                className="text-base font-extrabold tabular-nums"
                style={{ color: "var(--text)" }}
              >
                {dataset.total_boxes}
              </div>
            </div>
            <div className="panel-flat px-2.5 py-2">
              <div className="label mb-0">Classes</div>
              <div
                className="text-base font-extrabold tabular-nums"
                style={{ color: "var(--text)" }}
              >
                {dataset.classes.length}
              </div>
            </div>
            <div className="panel-flat px-2.5 py-2">
              <div className="label mb-0">Splits</div>
              <div
                className="text-base font-extrabold tabular-nums"
                style={{ color: "var(--text)" }}
              >
                {dataset.splits.length}
              </div>
            </div>
          </div>

          <div
            className="rounded-xl border px-3 py-2.5"
            style={{
              borderColor: "var(--border)",
              background: "var(--surface-2)",
            }}
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span
                className="text-[10px] font-semibold uppercase tracking-wide"
                style={{ color: "var(--muted)" }}
              >
                Source
              </span>
              <span
                className="text-[10px] font-semibold uppercase tracking-wide"
                style={{ color: "var(--muted)" }}
              >
                {dataset.image_extensions}
              </span>
            </div>
            <div
              className="mt-0.5 break-all font-mono text-[11px]"
              style={{ color: "var(--text-soft)" }}
              title={dataset.source}
            >
              {dataset.source}
            </div>
            <div
              className="mt-1 truncate font-mono text-[10.5px]"
              style={{ color: "var(--muted)" }}
              title={dataset.yaml_path}
            >
              data.yaml: {dataset.yaml_path}
            </div>
          </div>

          <div>
            <div className="label mb-1">data.yaml classes</div>
            {dataset.classes.length ? (
              <div className="scroll-thin flex max-h-20 flex-wrap gap-1.5 overflow-auto pr-1">
                {dataset.classes.map((name, index) => (
                  <span
                    key={`${index}-${name}`}
                    className="inline-flex items-center gap-1 rounded-full border px-2 py-0.5 font-mono text-[10.5px]"
                    style={{
                      borderColor: "var(--border)",
                      background: "var(--surface-2)",
                      color: "var(--text-soft)",
                    }}
                  >
                    <span style={{ color: "var(--accent)" }}>#{index}</span>
                    {name}
                  </span>
                ))}
              </div>
            ) : (
              <div className="text-[11px]" style={{ color: "var(--muted)" }}>
                None declared in data.yaml.
              </div>
            )}
          </div>

          <Field
            label="Splits to process"
            hint={
              split === "all"
                ? "All labeled splits are processed; the output ZIP preserves split folders."
                : `Only the '${split}' split is processed.`
            }
          >
            <Select
              value={split}
              onChange={(event) => onSplitChange(event.target.value)}
              disabled={disabled}
              className="!py-2 text-xs"
            >
              <option value="all">
                All labeled splits · {dataset.eligible_images} image(s) ·{" "}
                {dataset.total_boxes} box(es)
              </option>
              {dataset.splits.map((item) => (
                <option key={item.name} value={item.name}>
                  {item.name} · {item.eligible_images} image(s) ·{" "}
                  {item.total_boxes} box(es)
                </option>
              ))}
            </Select>
            <div
              className="mt-1.5 text-[11px]"
              style={{ color: "var(--muted)" }}
            >
              Selected:{" "}
              <span
                className="font-semibold tabular-nums"
                style={{ color: "var(--text-soft)" }}
              >
                {selectedStat?.eligible_images ?? 0} image(s) ·{" "}
                {selectedStat?.total_boxes ?? 0} box(es)
              </span>
            </div>
          </Field>

          {error ? (
            <div
              role="alert"
              className="flex items-start gap-1.5 rounded-lg px-2.5 py-2 text-[11px]"
              style={{
                background:
                  "color-mix(in srgb, var(--danger) 12%, transparent)",
                color: "var(--danger)",
              }}
            >
              <AlertCircle size={13} className="mt-0.5 shrink-0" />
              <span className="break-words">{error}</span>
            </div>
          ) : null}
        </div>
      )}

      <DatasetImportDrawer
        mode="yolo"
        open={drawerOpen}
        onClose={() => setDrawerOpen(false)}
        allowLocalImport={allowLocalImport}
        onYoloDataset={(next) => {
          onDatasetImported(next);
          toast(
            `Dataset accepted · ${next.eligible_images} image(s) across ${next.splits.length} split(s).`,
            "success",
          );
        }}
      />
    </DatasetCard>
  );
}
