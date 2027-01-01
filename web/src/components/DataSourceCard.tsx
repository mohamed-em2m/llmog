import { useEffect, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Database,
  FolderOpen,
  RefreshCw,
} from "lucide-react";
import type {
  BatchTask,
  DatasetProvidersMeta,
  FolderSourceSummary,
  ManagedDataset,
} from "../lib/types";
import { validateImageDataset, validateYoloDataset } from "../lib/api";
import { useApp } from "../state/AppContext";
import { Badge, Button, Card, CardHeader, EmptyState, Field, Segmented, Select, TextInput } from "./ui";
import { SourceImportDrawer } from "./SourceImportDrawer";

export type DataSourceMode = "folder" | "dataset";

export interface FolderSourceState {
  path: string;
  summary: FolderSourceSummary | null;
  error: string | null;
  validating: boolean;
}

const SOURCE_LABELS: Record<string, string> = {
  path: "Server folder",
  url: "Direct URL",
  archive: "Archive",
  kaggle: "Kaggle",
  huggingface: "Hugging Face",
  roboflow: "Roboflow",
};

function countLabel(task: BatchTask, summary: FolderSourceSummary | ManagedDataset): string {
  if (task === "reclassification") {
    return `${summary.eligible_images} image(s) · ${summary.total_boxes} box(es)`;
  }
  return `${summary.eligible_images} image(s)`;
}

function DatasetStats({
  task,
  dataset,
  maxImages,
}: {
  task: BatchTask;
  dataset: ManagedDataset;
  maxImages?: number | null;
}) {
  const effectiveCount =
    maxImages != null && maxImages > 0 && maxImages < dataset.eligible_images
      ? `${maxImages} / ${dataset.eligible_images}`
      : String(dataset.eligible_images);
  if (task === "free_annotation") {
    return (
      <div className="grid grid-cols-2 gap-2">
        <div className="panel-flat px-2.5 py-2">
          <div className="label mb-0">Eligible images</div>
          <div
            className="text-base font-extrabold tabular-nums"
            style={{ color: "var(--text)" }}
          >
            {effectiveCount}
          </div>
        </div>
        <div className="panel-flat px-2.5 py-2">
          <div className="label mb-0">Dataset type</div>
          <div
            className="text-sm font-extrabold"
            style={{ color: "var(--text)" }}
          >
            Image collection
          </div>
        </div>
      </div>
    );
  }
  return (
    <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
      <div className="panel-flat px-2.5 py-2">
        <div className="label mb-0">Eligible images</div>
        <div
          className="text-base font-extrabold tabular-nums"
          style={{ color: "var(--text)" }}
        >
          {effectiveCount}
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
  );
}

function SourceInfo({
  task,
  dataset,
}: {
  task: BatchTask;
  dataset: FolderSourceSummary | ManagedDataset;
}) {
  return (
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
          {task === "reclassification" ? "YOLO dataset" : "Image source"}
        </span>
      </div>
      <div
        className="mt-0.5 break-all font-mono text-[11px]"
        style={{ color: "var(--text-soft)" }}
        title={"source" in dataset ? dataset.source : dataset.path}
      >
        {"source" in dataset ? dataset.source : dataset.path}
      </div>
      {"yaml_path" in dataset && dataset.yaml_path ? (
        <div
          className="mt-1 truncate font-mono text-[10.5px]"
          style={{ color: "var(--muted)" }}
          title={dataset.yaml_path}
        >
          data.yaml: {dataset.yaml_path}
        </div>
      ) : null}
    </div>
  );
}

export function DataSourceCard({
  task,
  mode,
  onModeChange,
  folder,
  onFolderPathChange,
  onValidateFolder,
  dataset,
  datasets,
  split,
  onSplitChange,
  onSelectDataset,
  onDatasetImported,
  onDatasetValidated,
  allowLocalImport = true,
  providerMeta = null,
  maxImportFiles = 200,
  disabled = false,
  maxImages,
}: {
  task: BatchTask;
  mode: DataSourceMode;
  onModeChange: (mode: DataSourceMode) => void;
  folder: FolderSourceState;
  onFolderPathChange: (path: string) => void;
  onValidateFolder: () => void;
  dataset: ManagedDataset | null;
  datasets: ManagedDataset[];
  split: string;
  onSplitChange: (split: string) => void;
  onSelectDataset: (id: string) => void;
  onDatasetImported: (dataset: ManagedDataset) => void;
  onDatasetValidated: (dataset: ManagedDataset) => void;
  allowLocalImport?: boolean;
  providerMeta?: DatasetProvidersMeta | null;
  maxImportFiles?: number;
  disabled?: boolean;
  maxImages?: number | null;
}) {
  const { toast } = useApp();
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [validating, setValidating] = useState(false);
  const [datasetError, setDatasetError] = useState<string | null>(null);
  const isYolo = task === "reclassification";

  useEffect(() => {
    setDatasetError(null);
  }, [dataset?.id, task]);

  const runValidateDataset = async () => {
    if (!dataset || validating) return;
    setValidating(true);
    setDatasetError(null);
    try {
      const res =
        dataset.kind === "yolo"
          ? await validateYoloDataset(dataset.id)
          : await validateImageDataset(dataset.id);
      onDatasetValidated(res.dataset);
      toast(
        `Dataset validated · ${res.dataset.eligible_images} image(s).`,
        "success",
      );
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Could not validate dataset.";
      setDatasetError(message);
      toast(message, "error");
    } finally {
      setValidating(false);
    }
  };

  const selectedSplitStat = isYolo ? catalogSplitStat(dataset, split) : null;

  const summary = folder.summary;

  return (
    <Card className="p-4">
      <CardHeader
        icon={<Database size={17} />}
        title="Data source"
        subtitle={
          isYolo
            ? "Work on one server folder or choose a validated YOLO dataset."
            : "Work on one server folder or choose a validated image dataset."
        }
        actions={
          mode === "dataset" && dataset ? (
            <div className="flex flex-wrap items-center justify-end gap-1.5">
              <Button
                variant="ghost"
                className="!px-2.5 !py-1.5 text-xs"
                disabled={disabled}
                onClick={() => setDrawerOpen(true)}
              >
                <FolderOpen size={13} /> Change source
              </Button>
              <Button
                variant="ghost"
                className="!px-2.5 !py-1.5 text-xs"
                loading={validating}
                disabled={disabled || validating}
                onClick={() => void runValidateDataset()}
              >
                <RefreshCw size={13} /> Validate again
              </Button>
            </div>
          ) : undefined
        }
      />

      <div className="mt-3">
        <Segmented
          value={mode}
          options={[
            { value: "folder", label: "Single folder" },
            { value: "dataset", label: "Dataset" },
          ]}
          onChange={(value) => {
            if (!disabled) onModeChange(value as DataSourceMode);
          }}
        />
      </div>

      {mode === "folder" ? (
        <div className="mt-4 flex flex-col gap-3">
          <Field
            label={isYolo ? "Server YOLO folder" : "Server image folder"}
            hint={
              isYolo
                ? "Folder containing data.yaml and matching images/labels folders or splits. Used directly without saving a dataset."
                : "Folder containing images. Used directly without saving a dataset."
            }
          >
            <div className="flex flex-col gap-2 sm:flex-row">
              <TextInput
                value={folder.path}
                onChange={(event) => onFolderPathChange(event.target.value)}
                placeholder={isYolo ? "/data/yolo-dataset" : "/data/images"}
                disabled={disabled || folder.validating}
                className="!py-2 font-mono text-[12.5px]"
              />
              <Button
                type="button"
                variant="ghost"
                loading={folder.validating}
                disabled={
                  disabled ||
                  folder.validating ||
                  !allowLocalImport ||
                  !folder.path.trim()
                }
                onClick={onValidateFolder}
                className="shrink-0 !px-3 !py-2 text-xs"
              >
                <RefreshCw size={13} /> Validate
              </Button>
            </div>
          </Field>

          {!allowLocalImport ? (
            <div
              className="flex items-start gap-1.5 text-[11px]"
              style={{ color: "var(--warn)" }}
            >
              <AlertCircle size={13} className="mt-0.5 shrink-0" />
              <span>
                Server folder paths are disabled. Choose a dataset or import one.
              </span>
            </div>
          ) : null}

          {folder.error ? (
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
              <span className="break-words">{folder.error}</span>
            </div>
          ) : null}

          {summary ? (
            <div className="flex flex-col gap-3">
              <div className="flex flex-wrap items-center gap-1.5">
                <Badge tone="ok">
                  <CheckCircle2 size={12} /> Validated
                </Badge>
                <Badge tone="neutral">Server folder</Badge>
                <Badge tone="accent">{countLabel(task, summary)}</Badge>
                {isYolo ? (
                  <Badge tone="neutral">
                    {summary.classes.length} class(es) · {summary.splits.length} split(s)
                  </Badge>
                ) : null}
              </div>
              <SourceInfo task={task} dataset={summary} />
              {isYolo ? (
                <Field
                  label="Splits to process"
                  hint={
                    split === "all"
                      ? "All labeled splits are processed; output preserves split folders."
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
                      All labeled splits · {summary.eligible_images} image(s) ·{" "}
                      {summary.total_boxes} box(es)
                    </option>
                    {summary.splits.map((item) => (
                      <option key={item.name} value={item.name}>
                        {item.name} · {item.eligible_images} image(s) ·{" "}
                        {item.total_boxes} box(es)
                      </option>
                    ))}
                  </Select>
                </Field>
              ) : null}
            </div>
          ) : (
            <div
              className="rounded-xl border px-3 py-2.5 text-[11.5px]"
              style={{
                borderColor: "var(--border)",
                background: "var(--surface-2)",
                color: "var(--muted)",
              }}
            >
              Validate the folder to inspect its images and use it for this run.
            </div>
          )}
        </div>
      ) : !dataset ? (
        <div className="mt-4">
          <EmptyState
            icon={<Database size={24} />}
            title={
              isYolo ? "No YOLO dataset yet" : "No image dataset yet"
            }
            description={
              isYolo
                ? "Import a server folder, archive URL or uploaded archive. The server validates data.yaml, class names and matching image/label pairs before accepting it."
                : "Import a server folder, dataset link or uploaded archive. Images are validated and saved as a reusable image dataset."
            }
            action={
              <Button
                onClick={() => setDrawerOpen(true)}
                className="!px-3 !py-1.5 text-xs"
              >
                <FolderOpen size={14} /> Import dataset
              </Button>
            }
          />
        </div>
      ) : (
        <div className="mt-4 flex flex-col gap-3">
          <div className="flex flex-wrap items-center gap-1.5">
            <Badge tone="ok">
              <CheckCircle2 size={12} /> Validated
            </Badge>
            <Badge tone="neutral">
              {SOURCE_LABELS[dataset.source_type] || dataset.source_type}
            </Badge>
            <Badge tone="accent">{countLabel(task, dataset)}</Badge>
            {isYolo ? (
              <Badge tone="neutral">
                {dataset.classes.length} class(es) · {dataset.splits.length} split(s)
              </Badge>
            ) : null}
          </div>

          {datasets.length > 1 ? (
            <Field label="Saved datasets">
              <Select
                value={dataset.id}
                onChange={(event) => onSelectDataset(event.target.value)}
                disabled={disabled}
                className="!py-2 text-xs"
              >
                {datasets.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.name} · {item.eligible_images} image(s)
                    {isYolo ? ` · ${item.splits.length} split(s)` : ""}
                  </option>
                ))}
              </Select>
            </Field>
          ) : null}

          <DatasetStats task={task} dataset={dataset} maxImages={maxImages} />
          <SourceInfo task={task} dataset={dataset} />

          {isYolo ? (
            <>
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
                <div className="mt-1.5 text-[11px]" style={{ color: "var(--muted)" }}>
                  Selected:{" "}
                  <span
                    className="font-semibold tabular-nums"
                    style={{ color: "var(--text-soft)" }}
                  >
                    {selectedSplitStat?.eligible_images ?? 0} image(s) ·{" "}
                    {selectedSplitStat?.total_boxes ?? 0} box(es)
                  </span>
                </div>
              </Field>
            </>
          ) : null}

          {datasetError ? (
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
              <span className="break-words">{datasetError}</span>
            </div>
          ) : null}
        </div>
      )}

      <SourceImportDrawer
        open={drawerOpen}
        onClose={() => setDrawerOpen(false)}
        mode={isYolo ? "yolo" : "images"}
        allowLocalImport={allowLocalImport}
        providerMeta={providerMeta}
        maxImportFiles={maxImportFiles}
        onDataset={(next) => {
          onDatasetImported(next);
          toast(
            `Dataset accepted · ${next.eligible_images} image(s).`,
            "success",
          );
        }}
      />
    </Card>
  );
}

function catalogSplitStat(dataset: ManagedDataset | null, split: string) {
  if (!dataset) return null;
  if (split === "all") return dataset;
  return dataset.splits.find((item) => item.name === split) ?? null;
}
