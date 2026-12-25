import { useEffect, useState } from "react";
import { BrainCircuit, Check, Copy, RotateCcw, Save, Sparkles } from "lucide-react";
import { useApp } from "../state/AppContext";
import type { PromptsSettings } from "../lib/types";
import { Badge, Button, Card, CardHeader, PageHeader, Spinner, Tabs, Tab, TabList, TabPanel, Textarea, Toggle } from "../components/ui";
import { copyText } from "../lib/format";

export function PromptsPage() {
  const { settings, meta, updateSettings, toast } = useApp();
  const [prompts, setPrompts] = useState<PromptsSettings | null>(null);
  const [saving, setSaving] = useState(false);
  const [tab, setTab] = useState("detector");

  useEffect(() => {
    if (!settings) return;
    setPrompts((prev) => prev || { ...settings.prompts });
  }, [settings]);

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
    setSaving(true);
    try {
      await updateSettings({ prompts });
      toast("Prompt templates saved.", "success");
    } catch (err) {
      toast(err instanceof Error ? err.message : "Could not save prompts.", "error");
    } finally {
      setSaving(false);
    }
  };

  const reset = (which: "detector" | "judge") => {
    setPrompts({
      ...prompts,
      detector_template: which === "detector" ? "" : prompts.detector_template,
      judge_template: which === "judge" ? "" : prompts.judge_template,
    });
  };

  return (
    <div className="flex flex-col gap-5">
      <PageHeader
        icon={<BrainCircuit size={19} />}
        title="Prompt Templates"
        subtitle="Override the detector and judge Jinja prompts used by the loop."
        actions={
          <Button onClick={save} loading={saving}>
            <Save size={15} /> Save prompts
          </Button>
        }
      />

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
                  value={prompts.detector_template}
                  placeholder={detectorDefault}
                  onChange={(value) => setPrompts({ ...prompts, detector_template: value })}
                  onReset={() => reset("detector")}
                  onCopy={() => copyText(prompts.detector_template || detectorDefault)}
                  customized={!!prompts.detector_template}
                  hint="Supports Jinja variables such as {{ categories_list }} and {{ category_definitions }}. Ask for JSON in <answer> tags."
                />
              </TabPanel>
              <TabPanel id="judge">
                <PromptEditor
                  value={prompts.judge_template}
                  placeholder={judgeDefault}
                  onChange={(value) => setPrompts({ ...prompts, judge_template: value })}
                  onReset={() => reset("judge")}
                  onCopy={() => copyText(prompts.judge_template || judgeDefault)}
                  customized={!!prompts.judge_template}
                  hint="Judge must return <score>, <feedback>, and <actions> blocks. Used when max rounds ≥ 2."
                />
              </TabPanel>
            </div>
          </Card>

      <div className="flex flex-col gap-4">
        <Card className="p-5">
          <CardHeader icon={<Sparkles size={17} />} title="Enable customization" subtitle="Use custom prompts for new runs." />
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
          <CardHeader icon={<BrainCircuit size={17} />} title="What the default asks for" subtitle="Reference contract for the model output." />
          <pre className="code-block scroll-thin mt-3 max-h-[260px] whitespace-pre-wrap text-[11px]">
{`Detector:
<answer>[{"label": "...", "bbox_2d": [x1, y1, x2, y2]}]</answer>
Coordinates are in the 0–1000 normalized space.

Judge:
<score>0-10</score>
<feedback>...</feedback>
<actions>...</actions>`}
          </pre>
          <div className="mt-3 text-[11px]" style={{ color: "var(--muted)" }}>
            Free mode allows empty categories. Strict/hybrid modes require at least one target class.
          </div>
        </Card>
        </div>
        </div>
      </Tabs>
    </div>
  );
}

function PromptEditor({
  value,
  placeholder,
  onChange,
  onReset,
  onCopy,
  customized,
  hint,
}: {
  value: string;
  placeholder: string;
  onChange: (value: string) => void;
  onReset: () => void;
  onCopy: () => Promise<boolean>;
  customized: boolean;
  hint: string;
}) {
  const { toast } = useApp();
  const shown = value || placeholder;
  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <Badge tone={customized ? "accent" : "neutral"}>
          {customized ? "Custom override active" : "Showing default template"}
        </Badge>
        <div className="flex items-center gap-1.5">
          <Button
            variant="ghost"
            className="!px-2 !py-1 text-xs"
            onClick={() =>
              void onCopy().then((ok: boolean) => toast(ok ? "Template copied." : "Copy blocked.", ok ? "success" : "error"))            }
          >
            <Copy size={13} /> Copy
          </Button>
          <Button variant="ghost" className="!px-2 !py-1 text-xs" onClick={onReset}>
            <RotateCcw size={13} /> Reset
          </Button>
          {customized ? (
            <Badge tone="ok">
              <Check size={12} /> editing
            </Badge>
          ) : null}
        </div>
      </div>
      <Textarea
        rows={20}
        value={shown}
        onChange={(e) => onChange(e.target.value)}
        className="code"
        spellCheck={false}
      />
      <div className="hint">{hint}</div>
    </div>
  );
}
