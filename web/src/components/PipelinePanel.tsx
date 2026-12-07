import { Flame, Gauge, Zap } from "lucide-react";
import type { PipelineSettings } from "../lib/types";
import { Collapsible, Field, RangeField, TextInput, Toggle } from "./ui";

export function PipelinePanel({
  value,
  onChange,
}: {
  value: PipelineSettings;
  onChange: (patch: Partial<PipelineSettings>) => void;
}) {
  return (
    <div className="flex flex-col gap-3">
      <div className="grid grid-cols-2 gap-3">
        <Field label="Detection rounds" hint="1 = detector only. 2+ enables the judge loop.">
          <TextInput
            type="number"
            min={1}
            max={10}
            value={value.max_rounds}
            onChange={(e) => onChange({ max_rounds: Math.max(1, Number(e.target.value) || 1) })}
          />
        </Field>
        <Field label="Score threshold" hint="Stop refining once the judge scores ≥ this.">
          <TextInput
            type="number"
            min={1}
            max={10}
            value={value.score_threshold}
            onChange={(e) => onChange({ score_threshold: Math.min(10, Math.max(1, Number(e.target.value) || 8)) })}
          />
        </Field>
      </div>

      <Collapsible
        title="Sampling & concurrency"
        subtitle="Detector/judge temperature and parallel image processing"
        right={<Flame size={15} />}
      >
        <div className="flex flex-col gap-4">
          <RangeField
            label="Detector temperature"
            value={value.detector_temp}
            min={0}
            max={1.5}
            step={0.05}
            onChange={(v) => onChange({ detector_temp: v })}
          />
          <RangeField
            label="Judge temperature"
            value={value.judge_temp}
            min={0}
            max={1.5}
            step={0.05}
            onChange={(v) => onChange({ judge_temp: v })}
          />
          <Field label="Concurrency" hint="Parallel images. Gemini endpoints are capped internally.">
            <div className="flex items-center gap-2">
              <Gauge size={15} style={{ color: "var(--muted)" }} />
              <TextInput
                type="number"
                min={1}
                max={64}
                value={value.concurrency}
                onChange={(e) => onChange({ concurrency: Math.max(1, Number(e.target.value) || 1) })}
              />
            </div>
          </Field>
        </div>
      </Collapsible>

      <div
        className="flex items-center justify-between rounded-xl border px-3 py-2.5"
        style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
      >
        <Toggle
          checked={value.write_yolo_labels}
          onChange={(v) => onChange({ write_yolo_labels: v })}
          label="Write YOLO labels"
          hint="Emit normalized .txt labels alongside JSON detections."
        />
        <Zap size={16} style={{ color: value.write_yolo_labels ? "var(--accent)" : "var(--muted)" }} />
      </div>
    </div>
  );
}
