import { Flame, Gauge, Zap } from "lucide-react";
import type { PipelineSettings } from "../lib/types";
import { Field, RangeField, TextInput, Toggle } from "./ui";

function Section({
  title,
  subtitle,
  icon,
  children,
}: {
  title: string;
  subtitle?: string;
  icon?: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <div className="border-t pt-3 first:border-t-0 first:pt-0" style={{ borderColor: "var(--border)" }}>
      <div className="mb-2.5 flex items-start gap-2">
        {icon ? <span className="mt-0.5 shrink-0" style={{ color: "var(--muted)" }}>{icon}</span> : null}
        <div className="min-w-0">
          <div className="text-xs font-bold" style={{ color: "var(--text)" }}>
            {title}
          </div>
          {subtitle ? (
            <div className="text-[11px]" style={{ color: "var(--muted)" }}>
              {subtitle}
            </div>
          ) : null}
        </div>
      </div>
      {children}
    </div>
  );
}

export function PipelinePanel({
  value,
  onChange,
}: {
  value: PipelineSettings;
  onChange: (patch: Partial<PipelineSettings>) => void;
}) {
  return (
    <div className="flex flex-col gap-4">
      <Section title="Loop basics" subtitle="Rounds and stopping score">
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
              onChange={(e) =>
                onChange({ score_threshold: Math.min(10, Math.max(1, Number(e.target.value) || 8)) })
              }
            />
          </Field>
        </div>
      </Section>

      <Section
        title="Sampling & concurrency"
        subtitle="Detector/judge temperature and parallel image processing"
        icon={<Flame size={15} />}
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
      </Section>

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
