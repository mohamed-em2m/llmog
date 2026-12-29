import { X } from "lucide-react";
import type { CategoryStrategy, Meta } from "../lib/types";
import { useApp } from "../state/AppContext";
import { Alert, Badge, Field, Segmented, Select, Textarea } from "./ui";

export interface CategoryValue {
  strategy: CategoryStrategy;
  preset: string;
  classes: string;
  definitions: string;
}

const PLACEHOLDERS: Record<CategoryStrategy, { classes: string; defs: string }> = {
  free: {
    classes: "Optional domain focus, e.g. industrial surface defects, vehicles…",
    defs: "Optional domain context or special instructions.",
  },
  hybrid: {
    classes: "Priority classes, e.g. hole, stain, tear, cut",
    defs: "Definitions for priority classes (novel classes may still be discovered).",
  },
  strict: {
    classes: "hole, stain, tear, cut, knot, weaving_defect",
    defs: "Write definitions for each target class.",
  },
};

export function parseClasses(value: string): string[] {
  return value
    .split(/[,\n]/)
    .map((item) => item.trim())
    .filter(Boolean);
}

export function CategoryPanel({
  value,
  onChange,
  meta,
  noun = "Categories",
  showPreset = true,
}: {
  value: CategoryValue;
  onChange: (patch: Partial<CategoryValue>) => void;
  meta: Meta | null;
  noun?: string;
  showPreset?: boolean;
}) {
  const { settings } = useApp();
  const presets = meta?.category_presets || {};
  const placeholder = PLACEHOLDERS[value.strategy] || PLACEHOLDERS.strict;
  const classes = parseClasses(value.classes);
  const decisions = settings?.endpoint_mode === "decisions";

  const applyPreset = (name: string) => {
    const preset = presets[name];
    if (preset && name !== "Custom / Blank") {
      onChange({ preset: name, classes: preset.classes, definitions: preset.defs });
    } else {
      onChange({ preset: name });
    }
  };

  const removeClass = (name: string) => {
    const next = classes.filter((item) => item !== name);
    onChange({ classes: next.join(", ") });
  };

  const labelFor = (strategy: CategoryStrategy) => {
    if (strategy === "free") return "Domain / focus hint (optional)";
    if (strategy === "hybrid") return "Priority target classes (comma-separated)";
    return "Target classes (strict, comma-separated)";
  };
  const defLabel = (strategy: CategoryStrategy) => {
    if (strategy === "free") return "Domain guidance (optional)";
    if (strategy === "hybrid") return "Priority definitions & novel-discovery guidance";
    return "Class definitions / distinguishing rules";
  };

  return (
    <div className="flex flex-col gap-3">
      <div>
        <div className="flex items-center justify-between gap-2">
          <div className="label">{noun} expectation mode</div>
          <Badge tone={classes.length ? "accent" : "neutral"}>
            {classes.length} class{classes.length === 1 ? "" : "es"}
          </Badge>
        </div>
        <Segmented
          value={value.strategy}
          options={[
            { value: "free", label: "Free" },
            { value: "hybrid", label: "Hybrid" },
            { value: "strict", label: "Strict" },
          ]}
          onChange={(strategy) => onChange({ strategy })}
        />
        <div className="hint">
          {value.strategy === "free"
            ? "The model discovers salient objects/anomalies with no fixed class constraint."
            : value.strategy === "hybrid"
              ? "Priority classes are enforced, but new classes can still be discovered."
              : "The model is restricted strictly to the listed classes."}
        </div>
        {decisions && value.strategy === "free" ? (
          <div className="mt-2">
            <Alert tone="warn">
              Decision models use closed-set categories only. Free mode will be rejected at run
              time — switch to Strict or Hybrid and list target classes.
            </Alert>
          </div>
        ) : null}
        {decisions && value.strategy !== "free" && classes.length === 0 ? (
          <div className="mt-2">
            <Alert tone="warn">Decision models require at least one explicit category.</Alert>
          </div>
        ) : null}
      </div>

      {showPreset ? (
        <Field label="Domain preset">
          <Select value={value.preset} onChange={(e) => applyPreset(e.target.value)}>
            {Object.keys(presets).length ? (
              Object.keys(presets).map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))
            ) : (
              <option value={value.preset}>{value.preset}</option>
            )}
          </Select>
        </Field>
      ) : null}

      <Field label={labelFor(value.strategy)}>
        <Textarea
          rows={2}
          value={value.classes}
          placeholder={placeholder.classes}
          onChange={(e) => onChange({ classes: e.target.value })}
        />
      </Field>

      {classes.length ? (
        <div className="flex flex-wrap gap-1.5">
          {classes.map((name) => (
            <span
              key={name}
              className="inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-semibold"
              style={{
                borderColor: "var(--border)",
                background: "var(--surface-2)",
                color: "var(--text-soft)",
              }}
            >
              {name}
              <button
                type="button"
                onClick={() => removeClass(name)}
                aria-label={`Remove ${name}`}
                title={`Remove ${name}`}
                className="rounded-full p-0.5 hover:bg-[var(--surface-3)]"
                style={{ color: "var(--muted)" }}
              >
                <X size={10} />
              </button>
            </span>
          ))}
        </div>
      ) : null}

      <Field label={defLabel(value.strategy)}>
        <Textarea
          rows={4}
          value={value.definitions}
          placeholder={placeholder.defs}
          onChange={(e) => onChange({ definitions: e.target.value })}
        />
      </Field>
    </div>
  );
}
