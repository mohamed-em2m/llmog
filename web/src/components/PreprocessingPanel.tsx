import { Grid3X3, Layers3, Palette, SlidersHorizontal, Sparkles, Wand2 } from "lucide-react";
import type { DecisionsSettings, EndpointMode, Preprocessing } from "../lib/types";
import { Field, Select, TextInput, Toggle } from "./ui";

const COLORS = ["red", "lime", "cyan", "yellow", "magenta", "white", "black", "custom"];

function num(value: string, fallback: number): number {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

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
    <div className="border-t pt-3" style={{ borderColor: "var(--border)" }}>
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

export function PreprocessingPanel({
  value,
  onChange,
  endpointMode = "local",
  decisions,
  onDecisionsChange,
}: {
  value: Preprocessing;
  onChange: (patch: Partial<Preprocessing>) => void;
  endpointMode?: EndpointMode;
  decisions?: DecisionsSettings;
  onDecisionsChange?: (patch: Partial<DecisionsSettings>) => void;
}) {
  const set = <K extends keyof Preprocessing>(key: K, v: Preprocessing[K]) =>
    onChange({ [key]: v } as Partial<Preprocessing>);
  const isDecisions = endpointMode === "decisions" && !!decisions && !!onDecisionsChange;

  return (
    <div className="flex flex-col gap-3">
      <div
        className="rounded-xl border px-3 py-2.5"
        style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
      >
        <Toggle
          checked={value.enabled}
          onChange={(enabled) => set("enabled", enabled)}
          label="Enable preprocessing"
          hint="Resize, contrast, grid overlay, SoM, tiling and crop verification."
        />
      </div>

      <Section
        title={isDecisions ? "Coordinate mode" : "Coordinate grid"}
        subtitle={
          isDecisions
            ? "Decisions API: box questions or grid-cell classification"
            : "Chat / external API: numeric 0–1000 axes or grid-cell classification"
        }
        icon={<Grid3X3 size={15} />}
      >
        {isDecisions && decisions && onDecisionsChange ? (
          <div className="grid grid-cols-2 gap-3">
            <Field
              label="Coordinate mode"
              hint="box = Jev Box questions; grid = classification-only row/column Choice questions."
            >
              <Select
                value={decisions.coord_mode}
                onChange={(e) => onDecisionsChange({ coord_mode: e.target.value })}
              >
                <option value="box">box</option>
                <option value="grid">grid</option>
              </Select>
            </Field>
            <Field label="Grid cells (N)" hint="N×N grid for grid coordinate mode.">
              <TextInput
                type="number"
                min={2}
                disabled={decisions.coord_mode !== "grid"}
                value={decisions.grid_cells}
                onChange={(e) =>
                  onDecisionsChange({ grid_cells: num(e.target.value, 10) })
                }
              />
            </Field>
          </div>
        ) : (
          <div className="grid grid-cols-2 gap-3">
            <Field label="Grid style">
              <Select
                value={value.grid_style}
                onChange={(e) => set("grid_style", e.target.value)}
              >
                <option value="Standard Red">Standard Red</option>
                <option value="standard">standard</option>
                <option value="fine">fine</option>
                <option value="coarse">coarse</option>
              </Select>
            </Field>
            <Field label="Coordinate mode" hint="numeric = 0–1000 axes; cell = 1..N grid labels.">
              <Select
                value={value.grid_coords}
                onChange={(e) => set("grid_coords", e.target.value)}
              >
                <option value="numeric">numeric</option>
                <option value="cell">cell</option>
              </Select>
            </Field>
            <Field label="Grid cells (N)">
              <TextInput
                type="number"
                min={2}
                disabled={value.grid_coords !== "cell"}
                value={value.grid_cells}
                onChange={(e) => set("grid_cells", num(e.target.value, 10))}
              />
            </Field>
            <Field label="Grid step (px)">
              <TextInput
                type="number"
                value={value.grid_step}
                onChange={(e) => set("grid_step", num(e.target.value, 250))}
              />
            </Field>
            <Field label="Line thickness (px)">
              <TextInput
                type="number"
                value={value.grid_line_width}
                onChange={(e) => set("grid_line_width", num(e.target.value, 1))}
              />
            </Field>
            <Field label="Label font size (0 = auto)">
              <TextInput
                type="number"
                value={value.grid_font_size}
                onChange={(e) => set("grid_font_size", num(e.target.value, 0))}
              />
            </Field>
            <Field label="Line colour">
              <Select
                value={value.grid_line_color}
                onChange={(e) => set("grid_line_color", e.target.value)}
              >
                {COLORS.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </Select>
            </Field>
            {value.grid_line_color === "custom" ? (
              <Field label="Custom line colour">
                <TextInput
                  value={value.grid_line_color_custom}
                  onChange={(e) => set("grid_line_color_custom", e.target.value)}
                />
              </Field>
            ) : null}
            <Field label="Text colour">
              <Select
                value={value.grid_text_color}
                onChange={(e) => set("grid_text_color", e.target.value)}
              >
                {COLORS.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </Select>
            </Field>
            {value.grid_text_color === "custom" ? (
              <Field label="Custom text colour">
                <TextInput
                  value={value.grid_text_color_custom}
                  onChange={(e) => set("grid_text_color_custom", e.target.value)}
                />
              </Field>
            ) : null}
            <Field label="Text backing colour">
              <Select
                value={value.grid_backing_color}
                onChange={(e) => set("grid_backing_color", e.target.value)}
              >
                {COLORS.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </Select>
            </Field>
            {value.grid_backing_color === "custom" ? (
              <Field label="Custom backing colour">
                <TextInput
                  value={value.grid_backing_color_custom}
                  onChange={(e) => set("grid_backing_color_custom", e.target.value)}
                />
              </Field>
            ) : null}
          </div>
        )}
      </Section>

      {!value.enabled ? (
        <div className="text-xs" style={{ color: "var(--muted)" }}>
          Preprocessing is off — the model receives the original image.
        </div>
      ) : (
        <div className="flex flex-col gap-4">
          <Section
            title="Resolution & resize"
            subtitle="Short-edge target, square padding, custom dimensions"
            icon={<SlidersHorizontal size={15} />}
          >
            <div className="grid grid-cols-2 gap-3">
              <Field label="Target short edge (px)">
                <TextInput
                  type="number"
                  value={value.short_edge}
                  onChange={(e) => set("short_edge", num(e.target.value, 1024))}
                />
              </Field>
              <Field label="Custom resize width">
                <TextInput
                  type="number"
                  disabled={!value.custom_resize_enabled}
                  value={value.custom_resize_width}
                  onChange={(e) => set("custom_resize_width", num(e.target.value, 1024))}
                />
              </Field>
              <Field label="Custom resize height">
                <TextInput
                  type="number"
                  disabled={!value.custom_resize_enabled}
                  value={value.custom_resize_height}
                  onChange={(e) => set("custom_resize_height", num(e.target.value, 1024))}
                />
              </Field>
              <div className="flex flex-col justify-end gap-2 pb-1">
                <Toggle
                  checked={value.pad_square}
                  onChange={(v) => set("pad_square", v)}
                  label="Pad to square"
                />
                <Toggle
                  checked={value.custom_resize_enabled}
                  onChange={(v) => set("custom_resize_enabled", v)}
                  label="Use custom resize"
                />
              </div>
            </div>
          </Section>

          <Section
            title="Contrast & cleanup"
            subtitle="CLAHE, gamma, white balance, denoise, sharpen"
            icon={<Wand2 size={15} />}
          >
            <div className="grid grid-cols-2 gap-3">
              <Field label="Contrast method">
                <Select
                  value={value.contrast_method}
                  onChange={(e) => set("contrast_method", e.target.value)}
                >
                  <option value="none">none</option>
                  <option value="clahe">clahe</option>
                  <option value="hist_eq">hist_eq</option>
                  <option value="gamma">gamma</option>
                </Select>
              </Field>
              <Field label="Gamma">
                <TextInput
                  type="number"
                  step="0.05"
                  value={value.gamma}
                  onChange={(e) => set("gamma", num(e.target.value, 1))}
                />
              </Field>
              <Field label="Denoise method">
                <Select
                  value={value.denoise_method}
                  onChange={(e) => set("denoise_method", e.target.value)}
                >
                  <option value="none">none</option>
                  <option value="median">median</option>
                  <option value="bilateral">bilateral</option>
                  <option value="gaussian">gaussian</option>
                </Select>
              </Field>
              <div className="flex flex-col justify-end gap-2 pb-1">
                <Toggle
                  checked={value.white_balance}
                  onChange={(v) => set("white_balance", v)}
                  label="Gray-world white balance"
                />
                <Toggle
                  checked={value.sharpen}
                  onChange={(v) => set("sharpen", v)}
                  label="Unsharp mask (sharpen)"
                />
              </div>
            </div>
          </Section>

          <Section
            title="Regions, SoM & tiling"
            subtitle="Set-of-Mark prompting, tiled detection, crop verification"
            icon={<Layers3 size={15} />}
          >
            <div className="grid grid-cols-2 gap-3">
              <Toggle
                checked={value.som_enabled}
                onChange={(v) => set("som_enabled", v)}
                label="Set-of-Mark prompting"
              />
              <Toggle
                checked={value.tiling_enabled}
                onChange={(v) => set("tiling_enabled", v)}
                label="Image tiling"
              />
              <Field label="Tile size (px)">
                <TextInput
                  type="number"
                  disabled={!value.tiling_enabled}
                  value={value.tile_size}
                  onChange={(e) => set("tile_size", num(e.target.value, 512))}
                />
              </Field>
              <Field label="Tile overlap (%)">
                <TextInput
                  type="number"
                  disabled={!value.tiling_enabled}
                  value={value.tile_overlap}
                  onChange={(e) => set("tile_overlap", num(e.target.value, 20))}
                />
              </Field>
              <Toggle
                checked={value.crop_verify_enabled}
                onChange={(v) => set("crop_verify_enabled", v)}
                label="Crop & verify validation"
              />
              <Field label="Crop context padding (%)">
                <TextInput
                  type="number"
                  disabled={!value.crop_verify_enabled}
                  value={value.crop_padding}
                  onChange={(e) => set("crop_padding", num(e.target.value, 15))}
                />
              </Field>
            </div>
          </Section>

          <Section
            title="API pixel bounds"
            subtitle="Send min_pixels / max_pixels for vision models"
            icon={<Sparkles size={15} />}
          >
            <div className="flex flex-col gap-3">
              <Toggle
                checked={value.send_pixel_bounds}
                onChange={(v) => set("send_pixel_bounds", v)}
                label="Send pixel bounds in API request"
              />
              <div className="grid grid-cols-2 gap-3">
                <Field label="min_pixels">
                  <TextInput
                    type="number"
                    disabled={!value.send_pixel_bounds}
                    value={value.min_pixels}
                    onChange={(e) => set("min_pixels", num(e.target.value, 200704))}
                  />
                </Field>
                <Field label="max_pixels">
                  <TextInput
                    type="number"
                    disabled={!value.send_pixel_bounds}
                    value={value.max_pixels}
                    onChange={(e) => set("max_pixels", num(e.target.value, 4194304))}
                  />
                </Field>
              </div>
            </div>
          </Section>
        </div>
      )}
    </div>
  );
}
