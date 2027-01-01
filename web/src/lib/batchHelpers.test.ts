import { describe, expect, it } from "vitest";
import {
  categorySummary,
  isLiveRun,
  pipelineSummary,
  shortTaskLabel,
  upsertRun,
} from "./batchHelpers";
import type { BatchRun } from "./types";

const baseRun: BatchRun = {
  id: "run-1",
  status: "running",
  message: "Processing",
  total: 10,
  done: 2,
  failed: 0,
  running: 1,
  images: [],
};

describe("batchHelpers", () => {
  it("upserts new runs at the front and merges existing runs in place", () => {
    const added = upsertRun([], baseRun);
    expect(added).toHaveLength(1);
    expect(added[0].source).toBe("live");

    const updated = upsertRun(added, { ...baseRun, done: 5, message: "Halfway" });
    expect(updated).toHaveLength(1);
    expect(updated[0].done).toBe(5);
    expect(updated[0].message).toBe("Halfway");
  });

  it("identifies live runs and short task labels", () => {
    expect(isLiveRun(baseRun)).toBe(true);
    expect(isLiveRun({ ...baseRun, status: "done" })).toBe(false);
    expect(shortTaskLabel("reclassification")).toBe("Reclass");
    expect(shortTaskLabel("free_annotation")).toBe("Annotate");
  });

  it("summarizes categories and pipeline settings", () => {
    expect(
      categorySummary({
        strategy: "strict",
        preset: "Custom / Blank",
        classes: "hole, stain",
        definitions: "",
      }),
    ).toBe("Strict · 2 class(es)");

    expect(
      pipelineSummary({
        max_rounds: 2,
        score_threshold: 8,
        detector_temp: 0.7,
        judge_temp: 0.2,
        concurrency: 4,
        customize_prompts: false,
        detector_template: "",
        judge_template: "",
        write_yolo_labels: true,
      }),
    ).toBe("2 rounds · score ≥ 8 · 4 workers · YOLO labels");
  });
});
