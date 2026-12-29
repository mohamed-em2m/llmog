import { describe, expect, it } from "vitest";
import {
  collectClassCounts,
  selectReviewEntries,
  type ReviewEntry,
  type ReviewOptions,
} from "./batchReview";

const baseOpts: ReviewOptions = {
  query: "",
  status: "all",
  minScore: null,
  classFilter: null,
  sort: "default",
};

function entry(partial: Partial<ReviewEntry> & { stem: string }): ReviewEntry {
  return {
    state: "done",
    score: 8,
    roundsDone: 1,
    boxes: [],
    ...partial,
  };
}

const entries: ReviewEntry[] = [
  entry({
    stem: "cat_01",
    score: 9,
    boxes: [
      { label: "cat", score: 0.9, bbox: [0, 0, 0.5, 0.5] },
      { label: "hat", score: 0.4, bbox: [0.1, 0.1, 0.2, 0.2] },
    ],
  }),
  entry({
    stem: "dog_02",
    score: 6,
    boxes: [{ label: "dog", score: 0.8, bbox: [0, 0, 1, 1] }],
  }),
  entry({ stem: "cat_03", state: "error", score: null, boxes: [] }),
  entry({ stem: "bird_04", state: "running", score: null, boxes: [] }),
];

describe("selectReviewEntries", () => {
  it("filters by filename query", () => {
    const res = selectReviewEntries(entries, { ...baseOpts, query: "CAT" });
    expect(res.map((e) => e.stem)).toEqual(["cat_01", "cat_03"]);
  });

  it("filters by status group", () => {
    expect(selectReviewEntries(entries, { ...baseOpts, status: "failed" }).map((e) => e.stem)).toEqual([
      "cat_03",
    ]);
    expect(selectReviewEntries(entries, { ...baseOpts, status: "active" }).map((e) => e.stem)).toEqual([
      "bird_04",
    ]);
  });

  it("applies min score while keeping active/pending rows", () => {
    const res = selectReviewEntries(entries, { ...baseOpts, minScore: 7 });
    expect(res.map((e) => e.stem)).toEqual(["cat_01", "bird_04"]);
  });

  it("filters by class label presence", () => {
    const res = selectReviewEntries(entries, { ...baseOpts, classFilter: "dog" });
    expect(res.map((e) => e.stem)).toEqual(["dog_02"]);
  });

  it("sorts by score descending and detections descending", () => {
    expect(
      selectReviewEntries(entries, { ...baseOpts, status: "done", sort: "score" }).map((e) => e.stem),
    ).toEqual(["cat_01", "dog_02"]);
    expect(
      selectReviewEntries(entries, { ...baseOpts, status: "done", sort: "detections" }).map(
        (e) => e.stem,
      ),
    ).toEqual(["cat_01", "dog_02"]);
  });

  it("does not mutate the input array", () => {
    const input = entries.slice();
    selectReviewEntries(input, { ...baseOpts, sort: "score" });
    expect(input).toEqual(entries);
  });
});

describe("collectClassCounts", () => {
  it("aggregates and sorts labels by frequency", () => {
    const counts = collectClassCounts(entries);
    expect(counts[0]).toEqual({ label: "cat", count: 1 });
    expect(counts.find((c) => c.label === "dog")?.count).toBe(1);
    expect(counts.map((c) => c.label).sort()).toEqual(["cat", "dog", "hat"]);
  });
});
