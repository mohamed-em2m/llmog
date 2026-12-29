import type { BatchBoxOverlay } from "./api";

export interface ReviewEntry {
  stem: string;
  state: string;
  score: number | null;
  roundsDone: number;
  boxes: BatchBoxOverlay[];
}

export type ReviewStatusFilter = "all" | "done" | "active" | "failed" | "pending";
export type ReviewSort = "default" | "score" | "detections";

export interface ReviewOptions {
  query: string;
  status: ReviewStatusFilter;
  minScore: number | null;
  classFilter: string | null;
  sort: ReviewSort;
}

const ACTIVE_STATES = new Set(["running", "queued", "pending"]);

export function classifyReviewState(state: string): Exclude<ReviewStatusFilter, "all"> {
  if (state === "done") return "done";
  if (state === "error" || state === "failed" || state === "cancelled") return "failed";
  if (ACTIVE_STATES.has(state)) return "active";
  return "pending";
}

/** Filter and sort grid entries without mutating the input array. */
export function selectReviewEntries(entries: ReviewEntry[], opts: ReviewOptions): ReviewEntry[] {
  const query = opts.query.trim().toLowerCase();
  let next = entries.filter((entry) => {
    if (query && !entry.stem.toLowerCase().includes(query)) return false;
    if (opts.status !== "all" && classifyReviewState(entry.state) !== opts.status) return false;
    if (opts.minScore !== null && classifyReviewState(entry.state) !== "active") {
      if (entry.score === null || entry.score === undefined) return false;
      if (entry.score < opts.minScore) return false;
    }
    if (opts.classFilter) {
      if (!entry.boxes.some((b) => b.label === opts.classFilter)) return false;
    }
    return true;
  });
  if (opts.sort === "score") {
    next = next.slice().sort((a, b) => (b.score ?? -1) - (a.score ?? -1));
  } else if (opts.sort === "detections") {
    next = next.slice().sort((a, b) => b.boxes.length - a.boxes.length);
  }
  return next;
}

/** Class labels present in a run, most frequent first. */
export function collectClassCounts(
  entries: ReviewEntry[],
): { label: string; count: number }[] {
  const counts = new Map<string, number>();
  entries.forEach((entry) => {
    entry.boxes.forEach((box) => {
      counts.set(box.label, (counts.get(box.label) || 0) + 1);
    });
  });
  return Array.from(counts.entries())
    .map(([label, count]) => ({ label, count }))
    .sort((a, b) => b.count - a.count || a.label.localeCompare(b.label));
}
