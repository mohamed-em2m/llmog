import { useEffect, useMemo, useState } from "react";
import {
  Calculator,
  Copy,
  Download,
  FileJson,
  ListChecks,
  Loader2,
  PenTool,
  Play,
  Sparkles,
} from "lucide-react";
import { useApp } from "../state/AppContext";
import { classifyRegions } from "../lib/api";
import type { CategoryStrategy, ClassifyResult, DrawSettings } from "../lib/types";
import { CategoryPanel, type CategoryValue } from "../components/CategoryPanel";
import { DrawCanvas } from "../components/DrawCanvas";
import { DetectionViewer } from "../components/DetectionViewer";
import { useRegionHistory, type Region } from "../lib/useRegionHistory";
import {
  Badge,
  Button,
  Card,
  CardHeader,
  EmptyState,
  Field,
  PageHeader,
  RangeField,
  Segmented,
  Select,
  Spinner,
  Textarea,
} from "../components/ui";
import { copyText, downloadUrl, fileToDataUrl } from "../lib/format";

export function DrawPage() {
  const { settings, meta, updateSettings, toast } = useApp();
  const history = useRegionHistory();
  const [image, setImage] = useState<{ src: string; name: string } | null>(null);
  const [loadingImage, setLoadingImage] = useState(false);
  const [category, setCategory] = useState<CategoryValue | null>(null);
  const [draw, setDraw] = useState<DrawSettings | null>(null);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<ClassifyResult | null>(null);
  const [activeTab, setActiveTab] = useState<"rows" | "yolo">("rows");
  const [autoMode, setAutoMode] = useState(false);

  useEffect(() => {
    if (!settings) return;
    setCategory(
      (prev) =>
        prev || {
          strategy: settings.draw.mode,
          preset: settings.draw.preset,
          classes: settings.draw.classes,
          definitions: settings.draw.definitions,
        },
    );
    setDraw((prev) => prev || { ...settings.draw });
  }, [settings]);

  const uploadImage = async (file: File) => {
    setLoadingImage(true);
    try {
      const src = await fileToDataUrl(file);
      setImage({ src, name: file.name });
      history.reset();
      setResult(null);
    } catch (err) {
      toast(err instanceof Error ? err.message : "Could not read image.", "error");
    } finally {
      setLoadingImage(false);
    }
  };

  const recognize = async (regions: Region[]) => {
    if (!image || !category || !draw || !regions.length) {
      toast("Upload an image and draw at least one region.", "error");
      return;
    }
    setBusy(true);
    setResult(null);
    try {
      await updateSettings({
        draw: {
          ...draw,
          mode: category.strategy,
          preset: category.preset,
          classes: category.classes,
          definitions: category.definitions,
        },
      });
      const res = await classifyRegions({
        image_base64: image.src,
        regions: regions.map((r) => ({ x1: r.x1, y1: r.y1, x2: r.x2, y2: r.y2 })),
        classes: category.classes,
        definitions: category.definitions,
        mode: category.strategy as CategoryStrategy,
        confidence: draw.confidence,
        padding: draw.padding,
        request_mode: draw.request_mode,
      });
      setResult(res);
      toast("Classification complete.", "success");
    } catch (err) {
      toast(err instanceof Error ? err.message : "Classification failed.", "error");
    } finally {
      setBusy(false);
    }
  };

  const handleAdd = (region: Region) => {
    history.add(region);
    if (autoMode) void recognize([...history.regions, region]);
  };

  const yoloDownload = () => {
    if (!result) return;
    const blob = new Blob([result.yolo], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    downloadUrl(url, "labels.txt");
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  };

  const jsonDownload = () => {
    if (!result) return;
    const blob = new Blob([JSON.stringify(result, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    downloadUrl(url, "classification.json");
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  };

  const classCount = useMemo(() => Object.keys(result?.class_map || {}).length, [result]);

  if (!settings || !meta || !category || !draw) {
    return (
      <div className="flex min-h-[40vh] items-center justify-center">
        <Spinner label="Loading draw workspace…" />
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-5">
      <PageHeader
        icon={<PenTool size={19} />}
        title="Draw & Recognize"
        subtitle={`${history.regions.length} region(s) drawn · ${image?.name || "no image loaded"}`}
        actions={
          <Button
            onClick={() => void recognize(history.regions)}
            loading={busy}
            disabled={!history.regions.length || !image}
          >
            <Play size={15} /> Recognize
          </Button>
        }
      />

      <div className="grid gap-5 xl:grid-cols-[1.4fr_minmax(340px,440px)]">
      <div className="flex flex-col gap-4">
        <DrawCanvas
          imageSrc={image?.src || null}
          regions={history.regions}
          onAdd={handleAdd}
          onRemove={history.remove}
          onClear={history.clear}
          onUndo={history.undo}
          onRedo={history.redo}
          canUndo={history.canUndo}
          canRedo={history.canRedo}
          onUpload={uploadImage}
          busy={loadingImage}
        />
        {result ? (
          <DetectionViewer
            imageUrl={image?.src || null}
            annotations={result.annotations}
            width={result.width}
            height={result.height}
            title="Classification result"
            showList
          />
        ) : null}
      </div>

      <div className="flex flex-col gap-4">
        <Card className="p-4">
          <CardHeader
            icon={<PenTool size={17} />}
            title="Classification setup"
            subtitle="Categories, workflow, and crop options."
          />
          <div className="mt-3">
            <CategoryPanel
              value={category}
              onChange={(patch) => setCategory({ ...category, ...patch })}
              meta={meta}
              noun="Class"
            />
          </div>

          <div className="mt-4 flex flex-col gap-3 border-t pt-4" style={{ borderColor: "var(--border)" }}>
            <div>
              <div className="label">Workflow mode</div>
              <Segmented
                value={autoMode ? "auto" : "manual"}
                onChange={(v) => setAutoMode(v === "auto")}
                options={[
                  { value: "manual", label: "Manual" },
                  { value: "auto", label: "Auto-recognize on draw" },
                ]}
              />
              <div className="hint">
                {autoMode
                  ? "Each new box, circle or stroke is classified immediately."
                  : "Draw regions freely, then click Recognize."}
              </div>
            </div>
            <RangeField
              label="Confidence threshold"
              value={draw.confidence}
              min={0}
              max={100}
              onChange={(v) => setDraw({ ...draw, confidence: v })}
              suffix="%"
            />
            <RangeField
              label="Crop padding"
              value={draw.padding}
              min={0}
              max={50}
              onChange={(v) => setDraw({ ...draw, padding: v })}
              suffix="%"
            />
            <Field label="Request mode">
              <Select
                value={draw.request_mode}
                onChange={(e) => setDraw({ ...draw, request_mode: e.target.value as DrawSettings["request_mode"] })}
              >
                <option value="sequential">Sequential — one request per region</option>
                <option value="parallel">Parallel — concurrent requests</option>
                <option value="batched">Batched — single request, N crops</option>
              </Select>
            </Field>
          </div>
        </Card>

        <Card className="flex flex-col p-4">
          <CardHeader
            icon={<ListChecks size={17} />}
            title="Recognition results"
            subtitle={result ? result.status : "Run recognition to populate classes and YOLO labels."}
            actions={
              result ? (
                <div className="flex items-center gap-1.5">
                  <Badge tone="accent">
                    <Calculator size={12} /> {classCount} classes
                  </Badge>
                  <Button variant="ghost" className="!px-2 !py-1 text-xs" onClick={jsonDownload}>
                    <FileJson size={13} /> JSON
                  </Button>
                </div>
              ) : null
            }
          />
          {result ? (
            <div className="mt-3 flex min-h-0 flex-col gap-3">
              <div className="grid grid-cols-3 gap-2">
                <Stat label="Regions" value={result.regions.length} />
                <Stat label="Labels" value={result.rows.filter((r) => !r.error && r.confidence >= draw.confidence).length} />
                <Stat label="New" value={result.discovered_classes.length} accent={result.discovered_classes.length > 0} />
              </div>

              <div className="flex items-center justify-between">
                <Segmented
                  value={activeTab}
                  onChange={(v) => setActiveTab(v)}
                  options={[
                    { value: "rows", label: "Classes" },
                    { value: "yolo", label: "YOLO" },
                  ]}
                />
                {activeTab === "yolo" ? (
                  <div className="flex items-center gap-1.5">
                    <Button
                      variant="ghost"
                      className="!px-2 !py-1 text-xs"
                      onClick={() =>
                        void copyText(result.yolo).then((ok) => toast(ok ? "Copied labels." : "Copy blocked.", ok ? "success" : "error"))
                      }
                    >
                      <Copy size={13} /> Copy
                    </Button>
                    <Button variant="ghost" className="!px-2 !py-1 text-xs" onClick={yoloDownload}>
                      <Download size={13} /> Download
                    </Button>
                  </div>
                ) : null}
              </div>

              {activeTab === "rows" ? (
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
                      <div className="flex items-center gap-2">
                        <span className="text-[10px] font-bold" style={{ color: "var(--muted)" }}>
                          #{row.index}
                        </span>
                        <span className="truncate text-xs font-bold" style={{ color: "var(--text)" }}>
                          {row.class}
                        </span>
                        {row.is_new ? <Badge tone="accent">new</Badge> : null}
                        <span className="ml-auto text-[10px] font-bold" style={{ color: "var(--muted)" }}>
                          {row.confidence.toFixed(0)}%
                        </span>
                      </div>
                      {row.reasoning ? (
                        <div className="mt-1 line-clamp-2 text-[11px]" style={{ color: "var(--muted)" }}>
                          {row.reasoning}
                        </div>
                      ) : null}
                    </div>
                  ))}
                  {result.rows.length === 0 ? (
                    <div className="py-2 text-center text-xs" style={{ color: "var(--muted)" }}>
                      No class rows returned.
                    </div>
                  ) : null}
                </div>
              ) : (
                <Textarea
                  readOnly
                  rows={14}
                  value={result.yolo}
                  className="code"
                  onFocus={(e) => e.target.select()}
                />
              )}
            </div>
          ) : (
            <EmptyState
              icon={busy ? <Loader2 size={22} className="animate-spin" /> : <Sparkles size={22} />}
              title={busy ? "Classifying regions…" : "No recognition yet"}
              description="Draw boxes over objects, choose a mode, then hit Recognize. You can classify each crop by class, get a YOLO mapping, and copy results."
            />
          )}
        </Card>
      </div>
      </div>
    </div>
  );
}

function Stat({ label, value, accent }: { label: string; value: number; accent?: boolean }) {
  return (
    <div className="panel-flat px-2.5 py-2 text-center">
      <div className="text-lg font-extrabold" style={{ color: accent ? "var(--accent)" : "var(--text)" }}>
        {value}
      </div>
      <div className="text-[10px] font-bold uppercase tracking-wide" style={{ color: "var(--muted)" }}>
        {label}
      </div>
    </div>
  );
}
