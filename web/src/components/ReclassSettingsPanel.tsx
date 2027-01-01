import {
  FileCog,
  SlidersHorizontal,
  Tag,
  Wand2,
} from "lucide-react";
import type {
  CategoryStrategy,
  ReclassSettings,
} from "../lib/types";
import { Collapsible, Field, Segmented, Select, TextInput, Textarea, Toggle } from "./ui";

export const DEFAULT_NONE_LABELS =
  "none,no_detection,nodetection,no_defect,background,unknown,negative,normal";

export const DEFAULT_RECLASS_SETTINGS: ReclassSettings = {
  class_mode: "hybrid",
  categories: "",
  definitions: "",
  init_class_map: true,
  conf_threshold: 2,
  max_workers: 1,
  height: 1024,
  width: 1024,
  image_size: null,
  crop_padding_pct: 0,
  recls_context: "crop",
  crop_resize_ratio: null,
  min_box_size: 0,
  small_box_action: "keep",
  drop_small_images: true,
  drop_none: true,
  none_labels: DEFAULT_NONE_LABELS,
  num_samples: null,
  shuffle: false,
  seed: 42,
  start_index: null,
  end_index: null,
  max_consecutive_failures: 20,
  abort_on_server_down: true,
};

function intValue(raw: string, fallback: number): number {
  const parsed = Number(raw);
  return Number.isFinite(parsed) ? Math.max(0, Math.trunc(parsed)) : fallback;
}

function optionalInt(raw: string): number | null {
  if (!raw.trim()) return null;
  const parsed = Number(raw);
  return Number.isFinite(parsed) ? Math.trunc(parsed) : null;
}

function optionalFloat(raw: string): number | null {
  if (!raw.trim()) return null;
  const parsed = Number(raw);
  return Number.isFinite(parsed) ? parsed : null;
}

function classModeHint(mode: CategoryStrategy): string {
  if (mode === "strict") {
    return "Only known classes (data.yaml names and seeded classes) are kept; unknown predictions are discarded.";
  }
  if (mode === "hybrid") {
    return "Known classes keep their ids while the model can still discover and append new classes.";
  }
  return "The model freely names classes; the known-class map is still used to assign stable YOLO ids.";
}

function classModeLabel(mode: CategoryStrategy): string {
  if (mode === "strict") return "Strict";
  if (mode === "hybrid") return "Hybrid";
  return "Free";
}

export function ReclassSettingsPanel({
  value,
  onChange,
  endpointMode,
}: {
  value: ReclassSettings;
  onChange: (patch: Partial<ReclassSettings>) => void;
  endpointMode?: string;
}) {
  const isDecision = endpointMode === "decisions";
  const set = <K extends keyof ReclassSettings>(
    key: K,
    next: ReclassSettings[K],
  ) => onChange({ [key]: next } as Partial<ReclassSettings>);

  const seedCount = value.categories
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean).length;
  const classSummary = `${classModeLabel(value.class_mode)}${
    value.init_class_map ? " · init from data.yaml" : " · empty class map"
  }${seedCount ? ` · ${seedCount} seed class(es)` : ""}`;

  const sizeLabel = value.image_size
    ? `${value.image_size}×${value.image_size} px`
    : `${value.width}×${value.height} px`;
  const relabelSummary = `${sizeLabel} · ${value.max_workers} worker(s) · low-conf ≤ ${value.conf_threshold} · ${
    value.recls_context === "crop" ? "box crop" : "full scene + SoM"
  }`;
  const filterSummary = `min box ${value.min_box_size}px · small boxes ${value.small_box_action} · ${
    value.drop_none ? "drop none-like" : "keep none-like"
  }${value.drop_small_images ? "" : " · keep empty small-image labels"}`;
  const advancedSummary = "Sampling, range and failure guards";

  return (
    <div className="flex flex-col gap-3">
      <Collapsible
        title="Class setup"
        subtitle={classSummary}
        defaultOpen
        right={<Tag size={15} />}
      >
        <div className="flex flex-col gap-4">
          <div>
            <div className="label">Class handling mode</div>
            <Segmented
              value={isDecision && value.class_mode === "free" ? "strict" : value.class_mode}
              options={[
                { value: "strict", label: "Strict" },
                { value: "hybrid", label: "Hybrid" },
                ...(isDecision ? [] : [{ value: "free" as const, label: "Free" }]),
              ]}
              onChange={(mode) => set("class_mode", mode)}
            />
            <div className="hint">
              {isDecision
                ? "Decision models are closed-set only: use Strict or Hybrid with data.yaml names or seed classes."
                : classModeHint(value.class_mode)}
            </div>
          </div>

          <div
            className="rounded-lg border px-3 py-2"
            style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
          >
            <Toggle
              checked={value.init_class_map}
              onChange={(v) => set("init_class_map", v)}
              label="Initialize class map from data.yaml"
              hint="Reuse the dataset's existing class names and ids as the known-class map."
            />
          </div>

          <Field
            label="Seed classes (optional, comma-separated)"
            hint="Merged with data.yaml class names; new names receive the next free class id."
          >
            <Textarea
              rows={2}
              value={value.categories}
              onChange={(e) => set("categories", e.target.value)}
              placeholder="hole, stain, tear, cut"
            />
          </Field>

          <Field
            label="Class definitions"
            hint="Optional one-per-line descriptions; merged with any descriptions found in data.yaml."
          >
            <Textarea
              rows={4}
              value={value.definitions}
              onChange={(e) => set("definitions", e.target.value)}
              placeholder={"- hole: missing material\n- stain: discoloration"}
            />
          </Field>
        </div>
      </Collapsible>

      <Collapsible
        title="Relabel options"
        subtitle={relabelSummary}
        defaultOpen
        right={<SlidersHorizontal size={15} />}
      >
        <div className="flex flex-col gap-4">
          <div className="grid grid-cols-2 gap-3">
            <Field label="Low-confidence threshold" hint="1–5; boxes at/below are logged.">
              <TextInput
                type="number"
                min={1}
                max={5}
                value={value.conf_threshold}
                onChange={(e) =>
                  set(
                    "conf_threshold",
                    Math.min(5, Math.max(1, Math.round(intValue(e.target.value, 2)))),
                  )
                }
              />
            </Field>
            <Field label="Workers" hint="Parallel images; Gemini is capped to 2.">
              <TextInput
                type="number"
                min={1}
                max={64}
                value={value.max_workers}
                onChange={(e) =>
                  set("max_workers", Math.min(64, Math.max(1, intValue(e.target.value, 1))))
                }
              />
            </Field>
            <Field label="Crop height (px)">
              <TextInput
                type="number"
                min={1}
                disabled={value.image_size !== null}
                value={value.image_size ?? value.height}
                onChange={(e) =>
                  set("height", Math.max(1, intValue(e.target.value, 1024)))
                }
              />
            </Field>
            <Field label="Crop width (px)">
              <TextInput
                type="number"
                min={1}
                disabled={value.image_size !== null}
                value={value.image_size ?? value.width}
                onChange={(e) =>
                  set("width", Math.max(1, intValue(e.target.value, 1024)))
                }
              />
            </Field>
            <Field label="Square size override (px)" hint="Blank uses height × width.">
              <TextInput
                type="number"
                min={1}
                value={value.image_size ?? ""}
                placeholder={`${value.height}×${value.width}`}
                onChange={(e) =>
                  set(
                    "image_size",
                    optionalInt(e.target.value) === null
                      ? null
                      : Math.max(1, optionalInt(e.target.value) || 1),
                  )
                }
              />
            </Field>
            <Field label="Crop resize ratio" hint="Blank = fixed letterbox to crop size.">
              <TextInput
                type="number"
                min={0.05}
                step="0.05"
                value={value.crop_resize_ratio ?? ""}
                placeholder="e.g. 1.0"
                onChange={(e) => set("crop_resize_ratio", optionalFloat(e.target.value))}
              />
            </Field>
          </div>

          <div>
            <div className="label">Reclassification context</div>
            <Segmented
              value={value.recls_context}
              options={[
                { value: "crop", label: "Box crop" },
                { value: "full_som", label: "Full scene + SoM" },
              ]}
              onChange={(context) => set("recls_context", context)}
            />
            <div className="hint">
              {value.recls_context === "crop"
                ? "Send each padded box crop to the model for relabeling."
                : "Send the full image with set-of-mark box labels as context."}
            </div>
          </div>

          <Field label="Crop context padding (%)" hint="Extra context around each box crop.">
            <TextInput
              type="number"
              min={0}
              step="1"
              value={value.crop_padding_pct}
              onChange={(e) => set("crop_padding_pct", Math.max(0, Number(e.target.value) || 0))}
            />
          </Field>
        </div>
      </Collapsible>

      <Collapsible
        title="Label filters"
        subtitle={filterSummary}
        right={<Wand2 size={15} />}
      >
        <div className="flex flex-col gap-4">
          <div className="grid grid-cols-2 gap-3">
            <Field label="Minimum box size (px)" hint="Boxes below this min side are filtered.">
              <TextInput
                type="number"
                min={0}
                value={value.min_box_size}
                onChange={(e) => set("min_box_size", intValue(e.target.value, 0))}
              />
            </Field>
            <Field label="Small-box action">
              <Select
                value={value.small_box_action}
                onChange={(e) =>
                  set("small_box_action", e.target.value === "drop" ? "drop" : "keep")
                }
              >
                <option value="keep">Keep original label</option>
                <option value="drop">Drop box</option>
              </Select>
            </Field>
          </div>

          <div
            className="rounded-lg border px-3 py-2"
            style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
          >
            <Toggle
              checked={value.drop_small_images}
              onChange={(v) => set("drop_small_images", v)}
              label="Do not write empty labels for all-small images"
              hint="When every box was filtered as too small, skip writing a false-negative label and record the stem instead."
            />
          </div>

          <div
            className="rounded-lg border px-3 py-2"
            style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
          >
            <Toggle
              checked={value.drop_none}
              onChange={(v) => set("drop_none", v)}
              label="Drop none-like predictions"
              hint="Treat model answers such as none/background/unknown as an empty prediction."
            />
          </div>

          <Field label="None-like labels" hint="Comma-separated normalized names treated as no detection.">
            <TextInput
              value={value.none_labels}
              onChange={(e) => set("none_labels", e.target.value)}
            />
          </Field>
        </div>
      </Collapsible>

      <Collapsible
        title="Advanced"
        subtitle={advancedSummary}
        right={<FileCog size={15} />}
      >
        <div className="flex flex-col gap-4">
          <div className="grid grid-cols-2 gap-3">
            <Field label="Max images" hint="Process only this many after sampling.">
              <TextInput
                type="number"
                min={1}
                value={value.num_samples ?? ""}
                placeholder="All eligible images"
                onChange={(e) => {
                  const parsed = optionalInt(e.target.value);
                  set("num_samples", parsed === null ? null : Math.max(1, parsed));
                }}
              />
            </Field>
            <Field label="Seed" hint="Used when shuffle is enabled.">
              <TextInput
                type="number"
                value={value.seed}
                onChange={(e) => set("seed", intValue(e.target.value, 42))}
              />
            </Field>
            <Field label="Start index" hint="Applied after shuffle.">
              <TextInput
                type="number"
                min={0}
                value={value.start_index ?? ""}
                placeholder="0"
                onChange={(e) => set("start_index", optionalInt(e.target.value))}
              />
            </Field>
            <Field label="End index" hint="Exclusive; blank = end of list.">
              <TextInput
                type="number"
                min={0}
                value={value.end_index ?? ""}
                placeholder="End"
                onChange={(e) => set("end_index", optionalInt(e.target.value))}
              />
            </Field>
            <Field label="Max consecutive failures" hint="Server-error circuit breaker.">
              <TextInput
                type="number"
                min={1}
                value={value.max_consecutive_failures}
                onChange={(e) =>
                  set(
                    "max_consecutive_failures",
                    Math.max(1, intValue(e.target.value, 20)),
                  )
                }
              />
            </Field>
          </div>

          <div
            className="rounded-lg border px-3 py-2"
            style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
          >
            <Toggle
              checked={value.shuffle}
              onChange={(v) => set("shuffle", v)}
              label="Shuffle image order"
              hint="Randomizes the eligible image list before range/sample selection."
            />
          </div>

          <div
            className="rounded-lg border px-3 py-2"
            style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
          >
            <Toggle
              checked={value.abort_on_server_down}
              onChange={(v) => set("abort_on_server_down", v)}
              label="Abort if inference server goes down"
              hint="Stop the run instead of writing empty labels when the server appears dead or out of memory."
            />
          </div>
        </div>
      </Collapsible>
    </div>
  );
}
