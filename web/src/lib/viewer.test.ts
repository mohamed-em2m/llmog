import { describe, expect, it } from "vitest";
import { colorForLabel, formatRunOptionLabel, hitTestBoxes, parseHud } from "./viewer";

describe("colorForLabel", () => {
  it("is deterministic and case/whitespace insensitive", () => {
    expect(colorForLabel("Cat")).toBe(colorForLabel(" cat "));
    expect(colorForLabel("cat")).toBe(colorForLabel("cat"));
  });

  it("returns a valid hex color for any label", () => {
    expect(colorForLabel("stain")).toMatch(/^#[0-9A-F]{6}$/i);
    expect(colorForLabel("")).toMatch(/^#[0-9A-F]{6}$/i);
  });
});

describe("hitTestBoxes", () => {
  const boxes = [
    { x: 0, y: 0, width: 100, height: 100 },
    { x: 20, y: 20, width: 30, height: 30 },
  ];

  it("returns null when clicking outside every box", () => {
    expect(hitTestBoxes(boxes, 200, 200)).toBeNull();
  });

  it("prefers the smaller nested box", () => {
    expect(hitTestBoxes(boxes, 25, 25)).toBe(1);
    expect(hitTestBoxes(boxes, 60, 60)).toBe(0);
  });

  it("treats box edges as inside", () => {
    expect(hitTestBoxes(boxes, 0, 0)).toBe(0);
    expect(hitTestBoxes(boxes, 100, 100)).toBe(0);
  });
});

describe("parseHud", () => {
  it("parses plain-text HUD values", () => {
    expect(parseHud("FPS: 12.5 | DETECTED: 3")).toEqual({
      fps: 12.5,
      detected: 3,
      status: null,
      raw: "FPS: 12.5 | DETECTED: 3",
    });
  });

  it("strips HTML and handles missing/placeholder values", () => {
    const parsed = parseHud('<div class="hud">FPS: -- | DETECTED: 7 | STATUS: tracking</div>');
    expect(parsed.fps).toBeNull();
    expect(parsed.detected).toBe(7);
    expect(parsed.status).toBe("tracking");
    expect(parsed.raw).toContain("FPS: --");
    expect(parsed.raw).not.toContain("<div");
  });

  it("returns nulls for empty input", () => {
    expect(parseHud("")).toEqual({ fps: null, detected: null, status: null, raw: "" });
  });
});

describe("formatRunOptionLabel", () => {
  it("includes label, count and time for annotated runs", () => {
    const label = formatRunOptionLabel({
      label: "Dataset · tiles",
      task: "free_annotation",
      total: 12,
      started_at: 1700000000,
      finished_at: null,
    });
    expect(label).toContain("Dataset · tiles");
    expect(label).toContain("12 img");
  });

  it("prefixes reclassification runs with Reclass", () => {
    const label = formatRunOptionLabel({
      task: "reclassification",
      planned: 5,
      status: "done",
    });
    expect(label.startsWith("Reclass")).toBe(true);
    expect(label).toContain("5 img");
  });
});
