import { useEffect, useMemo, useRef, useState } from "react";
import {
  BrainCircuit,
  Copy,
  Pencil,
  RotateCcw,
  Save,
  Sparkles,
} from "lucide-react";
import { useApp } from "../state/AppContext";
import type { PromptsSettings } from "../lib/types";
import {
  Alert,
  Badge,
  Button,
  Card,
  CardHeader,
  PageHeader,
  SaveBar,
  Spinner,
  Tabs,
  Tab,
  TabList,
  TabPanel,
  Textarea,
  Toggle,
} from "../components/ui";
import { copyText } from "../lib/format";
import { isDirty, snapshot } from "../lib/dirty";

const VARIABLES: Record<"detector" | "judge", string[]> = {
  detector: ["categories_list", "category_definitions", "feedback_block", "grid_cells"],
  judge: ["category_definitions", "detections_json"],
};

export function PromptsPage() {
  const { settings, meta, updateSettings, toast } = useApp();
  const [prompts, setPrompts] = useState<PromptsSettings | null>(null);
  const [baseline, setBaseline] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [tab, setTab] = useState("detector");

  useEffect(() => {
    if (!settings || prompts !== null) return;
    setPrompts({ ...settings.prompts });
    setBaseline(snapshot(settings.prompts));
  }, [settings, prompts]);

  const dirty = useMemo(
    () => (prompts && baseline !== null ? isDirty(snapshot(prompts), baseline) : false),
    [prompts, baseline],
  );

  useEffect(() => {
    if (!dirty) return;
    const handler = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = "";
    };
    window.addEventListener("beforeunload", handler);
    return () => window.removeEventListener("beforeunload", handler);
  }, [dirty]);

  if (!settings || !meta || !prompts) {
    return (
      <div className="flex min-h-[40vh] items-center justify-center">
        <Spinner label="Loading prompt templates…" />
      </div>
    );
  }

  const detectorDefault = meta.prompt_defaults.detector;
  const judgeDefault = meta.prompt_defaults.judge;

  const save = async () => {
    if (!prompts) return;
    setSaving(true);
    try {
      await updateSettings({ prompts });
      setBaseline(snapshot(prompts));
      toast("Prompt templates saved.", "success");
    } catch (err) {
      toast(err instanceof Error ? err.message : "Could not save prompts.", "error");
    } finally {
      setSaving(false);
    }
  };

  const discard = () => {
    const base = { ...settings.prompts };
    setPrompts(base);
    setBaseline(snapshot(base));
  };

  const updateDetector = (value: string) => {
    setPrompts((prev) =>
      prev ? { ...prev, detector_template: value, customize: prev.customize || value !== "" } : prev,
    );
  };
  const updateJudge = (value: string) => {
    setPrompts((prev) =>
      prev ? { ...prev, judge_template: value, customize: prev.customize || value !== "" } : prev,
    );
  };

  const reset = (which: "detector" | "judge") => {
    setPrompts({
      ...prompts,
      detector_template: which === "detector" ? "" : prompts.detector_template,
      judge_template: which === "judge" ? "" : prompts.judge_template,
    });
  };

  const disabledWithOverrides =
    !prompts.customize &&
    (!!prompts.detector_template || !!prompts.judge_template);

  return (
    <div className="flex flex-col gap-5">
      <PageHeader
        icon={<BrainCircuit size={19} />}
        title="Prompt Templates"
        subtitle="Override the detector and judge Jinja prompts used by the loop."
        actions={
          <>
            <Button onClick={save} loading={saving} disabled={!dirty}>
              <Save size={15} /> Save prompts
            </Button>
          </>
        }
      />

      {disabledWithOverrides ? (
        <Alert
          tone="warn"
          title="Custom overrides are saved but disabled"
          action={
            <Button
              variant="ghost"
              className="!px-2.5 !py-1 text-xs"
              onClick={() => setPrompts({ ...prompts, customize: true })}
            >
              Enable
            </Button>
          }
        >
          Runs currently use the built-in prompts. Turn on “Use custom prompts” to apply your
          overrides.
        </Alert>
      ) : null}

      <Tabs value={tab} onChange={setTab}>
        <TabList>
          <Tab id="detector">Detector prompt</Tab>
          <Tab id="judge">Judge prompt</Tab>
        </TabList>

        <div className="mt-4 grid gap-5 xl:grid-cols-[minmax(0,1fr)_320px]">
          <Card className="p-5">
            <CardHeader
              icon={<BrainCircuit size={18} />}
              title={tab === "detector" ? "Detector prompt" : "Judge prompt"}
              subtitle={
                tab === "detector"
                  ? "Used by every detection round to locate objects or anomalies."
                  : "Critiques detections and returns score, feedback, and refinement actions."
              }
            />
            <div className="mt-4">
              <TabPanel id="detector">
                <PromptEditor
                  kind="detector"
                  value={prompts.detector_template}
                  defaultValue={detectorDefault}
                  onChange={updateDetector}
                  onReset={() => reset("detector")}
                  onLoadDefault={() => updateDetector(detectorDefault)}
                  onCopy={() => copyText(prompts.detector_template || detectorDefault)}
                  customized={!!prompts.detector_template}
                  hint="Supports Jinja variables such as {{ categories_list }}, {{ category_definitions }}, {{ feedback_block }}, and {{ grid_cells }}. Ask for JSON in <answer> tags. In numeric mode return bbox_2d (0–1000); in grid-cell mode return top_left_cell / bottom_right_cell (1..N)."
                />
              </TabPanel>
              <TabPanel id="judge">
                <PromptEditor
                  kind="judge"
                  value={prompts.judge_template}
                  defaultValue={judgeDefault}
                  onChange={updateJudge}
                  onReset={() => reset("judge")}
                  onLoadDefault={() => updateJudge(judgeDefault)}
                  onCopy={() => copyText(prompts.judge_template || judgeDefault)}
                  customized={!!prompts.judge_template}
                  hint="Judge must return <score>, <feedback>, and <actions> blocks using numeric 0–1000 coordinates. Used when max rounds ≥ 2."
                />
              </TabPanel>
            </div>
          </Card>

          <div className="flex flex-col gap-4">
            <Card className="p-5">
              <CardHeader
                icon={<Sparkles size={17} />}
                title="Enable customization"
                subtitle="Use custom prompts for new runs."
              />
              <div className="mt-3">
                <Toggle
                  checked={prompts.customize}
                  onChange={(v) => setPrompts({ ...prompts, customize: v })}
                  label="Use custom prompts"
                  hint="When off, the built-in detector and judge prompts are used."
                />
              </div>
              <div className="mt-4 flex flex-col gap-1.5 text-xs" style={{ color: "var(--muted)" }}>
                <div className="flex items-center justify-between">
                  <span>Detector override</span>
                  <Badge tone={prompts.detector_template ? "accent" : "neutral"}>
                    {prompts.detector_template ? "custom" : "default"}
                  </Badge>
                </div>
                <div className="flex items-center justify-between">
                  <span>Judge override</span>
                  <Badge tone={prompts.judge_template ? "accent" : "neutral"}>
                    {prompts.judge_template ? "custom" : "default"}
                  </Badge>
                </div>
              </div>
            </Card>

            <Card className="p-5">
              <CardHeader
                icon={<BrainCircuit size={17} />}
                title="What the default asks for"
                subtitle="Reference contract for the model output."
              />
              <pre className="code-block scroll-thin mt-3 max-h-[260px] whitespace-pre-wrap text-[11px]">
{`Detector (numeric grid mode, default):
<answer>[{"label": "...", "bbox_2d": [x1, y1, x2, y2]}]</answer>
Coordinates are in the 0–1000 normalized space.

Detector (grid-cell mode):
<answer>[{"label": "...", "top_left_cell": [col, row], "bottom_right_cell": [col, row]}]</answer>
Cells are 1..N on an N × N grid, (1,1) top-left.

Judge (both paths):
<score>0-10</score>
<feedback>...</feedback>
<actions>...</actions>
Actions always use numeric 0–1000 coordinates.`}
              </pre>
              <div className="mt-3 text-[11px]" style={{ color: "var(--muted)" }}>
                Free mode allows empty categories. Strict/hybrid modes require at least one target class.
              </div>
            </Card>
          </div>
        </div>
      </Tabs>

      <SaveBar
        visible={dirty}
        label="Unsaved prompt changes"
        saving={saving}
        onSave={() => void save()}
        onDiscard={discard}
        saveLabel="Save prompts"
      />
    </div>
  );
}

function PromptEditor({
  kind,
  value,
  defaultValue,
  onChange,
  onReset,
  onLoadDefault,
  onCopy,
  customized,
  hint,
}: {
  kind: "detector" | "judge";
  value: string;
  defaultValue: string;
  onChange: (value: string) => void;
  onReset: () => void;
  onLoadDefault: () => void;
  onCopy: () => Promise<boolean>;
  customized: boolean;
  hint: string;
}) {
  const { toast } = useApp();
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const shown = value || defaultValue;
  const missingTag =
    kind === "detector"
      ? !shown.includes("<answer>")
      : !shown.includes("<score>") || !shown.includes("<feedback>");

  const insertVariable = (name: string) => {
    const token = `{{ ${name} }}`;
    const el = textareaRef.current;
    if (!el) {
      onChange(shown + token);
      return;
    }
    const start = el.selectionStart ?? shown.length;
    const end = el.selectionEnd ?? shown.length;
    const next = shown.slice(0, start) + token + shown.slice(end);
    onChange(next);
    window.setTimeout(() => {
      el.focus();
      const pos = start + token.length;
      el.setSelectionRange(pos, pos);
    }, 0);
  };

  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <Badge tone={customized ? "accent" : "neutral"}>
          {customized ? "Custom override" : "Showing default template"}
        </Badge>
        <div className="flex flex-wrap items-center gap-1.5">
          <Button
            variant="ghost"
            className="!px-2 !py-1 text-xs"
            onClick={() =>
              void onCopy().then((ok: boolean) =>
                toast(ok ? "Template copied." : "Copy blocked.", ok ? "success" : "error"),
              )
            }
          >
            <Copy size={13} /> Copy
          </Button>
          {customized ? (
            <Button variant="ghost" className="!px-2 !py-1 text-xs" onClick={onReset}>
              <RotateCcw size={13} /> Reset to default
            </Button>
          ) : (
            <Button variant="ghost" className="!px-2 !py-1 text-xs" onClick={onLoadDefault}>
              <Pencil size={13} /> Load default to edit
            </Button>
          )}
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-1.5">
        <span className="text-[11px]" style={{ color: "var(--muted)" }}>
          Insert variable:
        </span>
        {VARIABLES[kind].map((name) => (
          <button
            key={name}
            type="button"
            onClick={() => insertVariable(name)}
            className="rounded-md border px-1.5 py-0.5 font-mono text-[10px] transition-colors hover:border-[var(--accent)]"
            style={{
              borderColor: "var(--border)",
              background: "var(--surface-2)",
              color: "var(--text-soft)",
            }}
            title={`Insert {{ ${name} }} at the cursor`}
          >
            {`{{ ${name} }}`}
          </button>
        ))}
      </div>

      <Textarea
        ref={textareaRef}
        rows={20}
        value={shown}
        onChange={(e) => onChange(e.target.value)}
        className="code"
        spellCheck={false}
      />
      {missingTag ? (
        <Alert tone="warn">
          {kind === "detector"
            ? "This template has no <answer> block — the detector expects JSON inside <answer>…</answer>."
            : "This template must include <score> and <feedback> blocks for the judge loop."}
        </Alert>
      ) : null}
      <div className="hint">{hint}</div>
    </div>
  );
}
