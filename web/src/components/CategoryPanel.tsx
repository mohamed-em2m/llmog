import type { CategoryStrategy, Meta } from "../lib/types";
import { Field, Segmented, Select, Textarea } from "./ui";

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
  const presets = meta?.category_presets || {};
  const placeholder = PLACEHOLDERS[value.strategy] || PLACEHOLDERS.strict;

  const applyPreset = (name: string) => {
    const preset = presets[name];
    if (preset && name !== "Custom / Blank") {
      onChange({ preset: name, classes: preset.classes, definitions: preset.defs });
    } else {
      onChange({ preset: name });
    }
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
        <div className="label">{noun} expectation mode</div>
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
