import { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Play,
  PenTool,
  RotateCw,
  Sparkles,
} from "lucide-react";
import { useApp } from "../state/AppContext";
import { classifyRegions } from "../lib/api";
import type {
  CategoryStrategy,
  ClassifyResult,
  DrawSettings,
} from "../lib/types";
import { CategoryPanel, type CategoryValue } from "../components/CategoryPanel";
import { ClassificationResults } from "../components/ClassificationResults";
import { DrawCanvas } from "../components/DrawCanvas";
import { useRegionHistory, type Region } from "../lib/useRegionHistory";
import {
  Alert,
  Badge,
  Button,
  Card,
  CardHeader,
  Collapsible,
  EmptyState,
  Field,
  PageHeader,
  RangeField,
  Segmented,
  Select,
  Spinner,
} from "../components/ui";
import { fileToDataUrl } from "../lib/format";

function regionSignature(regions: Region[]): string {
  return regions
    .map(
      (r) =>
        `${r.id}:${r.kind || "box"}:${r.x1.toFixed(1)},${r.y1.toFixed(1)},${r.x2.toFixed(1)},${r.y2.toFixed(1)}`,
    )
    .join("|");
}

export function DrawPage() {
  const { settings, meta, updateSettings, toast } = useApp();
  const history = useRegionHistory();
  const [image, setImage] = useState<{ src: string; name: string } | null>(null);
  const [imageSeq, setImageSeq] = useState(0);
  const [loadingImage, setLoadingImage] = useState(false);
  const [category, setCategory] = useState<CategoryValue | null>(null);
  const [draw, setDraw] = useState<DrawSettings | null>(null);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<ClassifyResult | null>(null);
  const [resultSig, setResultSig] = useState<string | null>(null);
  const [autoMode, setAutoMode] = useState(false);
  const [viewport, setViewport] = useState<"draw" | "results">("draw");
  const requestSeqRef = useRef(0);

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

  const currentSig = useMemo(
    () => (image ? `${imageSeq}:${regionSignature(history.regions)}` : ""),
    [image, imageSeq, history.regions],
  );
  const stale = !!result && currentSig !== resultSig && !busy;

  const uploadImage = async (file: File) => {
    setLoadingImage(true);
    try {
      const src = await fileToDataUrl(file);
      requestSeqRef.current += 1;
      setBusy(false);
      setImage({ src, name: file.name });
      setImageSeq((n) => n + 1);
      history.reset();
      setResult(null);
      setResultSig(null);
      setViewport("draw");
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
    const seq = ++requestSeqRef.current;
    const sig = `${imageSeq}:${regionSignature(regions)}`;
    setBusy(true);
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
      if (seq !== requestSeqRef.current) return;
      setResult(res);
      setResultSig(sig);
      if (!autoMode) setViewport("results");
      toast("Classification complete.", "success");
    } catch (err) {
      if (seq === requestSeqRef.current) {
        toast(err instanceof Error ? err.message : "Classification failed.", "error");
      }
    } finally {
      if (seq === requestSeqRef.current) setBusy(false);
    }
  };

  const handleAdd = (region: Region) => {
    history.add(region);
    if (autoMode) void recognize([...history.regions, region]);
  };

  if (!settings || !meta || !category || !draw) {
    return (
      <div className="flex min-h-[40vh] items-center justify-center">
        <Spinner label="Loading draw workspace…" />
      </div>
    );
  }

  const regionCount = history.regions.length;

  return (
    <div className="flex flex-col gap-5">
      <PageHeader
        icon={<PenTool size={19} />}
        title="Draw & Recognize"
        subtitle={`${regionCount} region(s) drawn · ${image?.name || "no image loaded"}`}
        actions={
          <Button
            onClick={() => void recognize(history.regions)}
            loading={busy}
            disabled={!regionCount || !image}
          >
            <Play size={15} /> Recognize
          </Button>
        }
      />

      <div className="grid gap-5 xl:grid-cols-[minmax(0,1.45fr)_minmax(320px,400px)]">
        <div className="flex min-w-0 flex-col gap-3">
          {stale ? (
            <Alert
              tone="warn"
              title="Regions changed since this result"
              action={
                regionCount ? (
                  <Button
                    variant="ghost"
                    className="!px-2 !py-1 text-xs"
                    onClick={() => void recognize(history.regions)}
                    loading={busy}
                  >
                    <RotateCw size={13} /> Re-run
                  </Button>
                ) : undefined
              }
            >
              The result below reflects an earlier set of {image ? "regions" : "images"} — run
              recognition again to update it.
            </Alert>
          ) : null}

          <Card className="overflow-hidden">
            <div className="px-3 pt-2">
              <div
                role="tablist"
                className="flex items-center gap-1"
                aria-label="Draw workspace view"
              >
                <button
                  type="button"
                  role="tab"
                  aria-selected={viewport === "draw"}
                  onClick={() => setViewport("draw")}
                  className="-mb-px inline-flex items-center gap-1.5 rounded-t-lg border-b-2 px-3.5 py-2 text-sm font-semibold transition-colors"
                  style={{
                    borderBottomColor: viewport === "draw" ? "var(--accent)" : "transparent",
                    background: viewport === "draw" ? "var(--accent-soft)" : "transparent",
                    color: viewport === "draw" ? "var(--accent-fg)" : "var(--muted)",
                  }}
                >
                  <PenTool size={14} /> Draw
                  <span
                    className="rounded-full px-1.5 py-0.5 text-[10px] font-bold tabular-nums"
                    style={{ background: "var(--surface-3)" }}
                  >
                    {regionCount}
                  </span>
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={viewport === "results"}
                  onClick={() => setViewport("results")}
                  className="-mb-px inline-flex items-center gap-1.5 rounded-t-lg border-b-2 px-3.5 py-2 text-sm font-semibold transition-colors"
                  style={{
                    borderBottomColor: viewport === "results" ? "var(--accent)" : "transparent",
                    background: viewport === "results" ? "var(--accent-soft)" : "transparent",
                    color: viewport === "results" ? "var(--accent-fg)" : "var(--muted)",
                  }}
                >
                  <Sparkles size={14} /> Results
                  {busy ? (
                    <Badge tone="warn">working</Badge>
                  ) : result ? (
                    <Badge tone={stale ? "warn" : "accent"}>
                      {result.rows.length} row{result.rows.length === 1 ? "" : "s"}
                    </Badge>
                  ) : null}
                </button>
              </div>
            </div>

            {viewport === "draw" ? (
              <div className="animate-fade-in">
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
                  height={540}
                  embedded
                />
              </div>
            ) : (
              <div className="animate-fade-in p-4">
                {result ? (
                  <ClassificationResults
                    result={result}
                    confidence={draw.confidence}
                    title="Recognition results"
                    subtitle={stale ? "Stale — regions changed after this run" : result.status}
                  />
                ) : busy ? (
                  <div className="flex min-h-[320px] items-center justify-center">
                    <Spinner label="Classifying regions…" />
                  </div>
                ) : (
                  <EmptyState
                    icon={<Sparkles size={24} />}
                    title="No recognition yet"
                    description="Draw boxes, circles or brush strokes on the image, then hit Recognize. Results include per-region classes, confidence and YOLO labels."
                    action={
                      <Button variant="ghost" onClick={() => setViewport("draw")}>
                        <PenTool size={14} /> Back to draw
                      </Button>
                    }
                  />
                )}
              </div>
            )}
          </Card>
        </div>

        <div className="flex flex-col gap-4">
          <Card className="p-4">
            <CardHeader
              icon={<PenTool size={17} />}
              title="Classification setup"
              subtitle="Classes, workflow and crop options."
            />
            <div className="mt-3">
              <CategoryPanel
                value={category}
                onChange={(patch) => setCategory({ ...category, ...patch })}
                meta={meta}
                noun="Class"
              />
            </div>

            <div
              className="mt-4 flex flex-col gap-3 border-t pt-4"
              style={{ borderColor: "var(--border)" }}
            >
              <div>
                <div className="label">Workflow mode</div>
                <Segmented
                  value={autoMode ? "auto" : "manual"}
                  onChange={(v) => setAutoMode(v === "auto")}
                  options={[
                    { value: "manual", label: "Manual" },
                    { value: "auto", label: "Auto on draw" },
                  ]}
                />
                <div className="hint">
                  {autoMode
                    ? "Each new box, circle or stroke is classified immediately."
                    : "Draw regions freely, then click Recognize."}
                </div>
              </div>

              <Collapsible
                title="Crop & request options"
                subtitle={`${draw.confidence}% confidence · ${draw.padding}% pad · ${draw.request_mode}`}
              >
                <div className="flex flex-col gap-3">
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
                      onChange={(e) =>
                        setDraw({
                          ...draw,
                          request_mode: e.target.value as DrawSettings["request_mode"],
                        })
                      }
                    >
                      <option value="sequential">Sequential — one request per region</option>
                      <option value="parallel">Parallel — concurrent requests</option>
                      <option value="batched">Batched — single request, N crops</option>
                    </Select>
                  </Field>
                </div>
              </Collapsible>
            </div>
          </Card>

          <Card className="p-3">
            <div className="flex items-start gap-2 text-[11px]" style={{ color: "var(--muted)" }}>
              <AlertTriangle size={13} className="mt-0.5 shrink-0" />
              <span>
                Shortcuts: <span className="kbd">B</span> box · <span className="kbd">O</span>{" "}
                ellipse · <span className="kbd">P</span> brush · <span className="kbd">E</span>{" "}
                eraser · <span className="kbd">H</span> pan · <span className="kbd">Space</span>{" "}
                hold to pan · <span className="kbd">Ctrl+Z</span> undo.
              </span>
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
}
