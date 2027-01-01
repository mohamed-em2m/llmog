import type { ImageClassifyResult } from "./types";

function csvCell(value: unknown): string {
  const text = String(value ?? "");
  if (/[",\n\r]/.test(text)) {
    return `"${text.replace(/"/g, '""')}"`;
  }
  return text;
}

export function exportClassificationCsv(
  results: ImageClassifyResult[],
  mode = "single",
  filename = "classification_results.csv",
): void {
  const header = ["filename", "class", "confidence", "reasoning", "mode"];
  const rows: string[] = [header.join(",")];

  for (const item of results) {
    if (item.error) {
      rows.push(
        [item.name, "error", 0, item.error, mode].map(csvCell).join(","),
      );
      continue;
    }
    if (!item.predictions.length) {
      rows.push([item.name, "none", 0, "", mode].map(csvCell).join(","));
      continue;
    }
    for (const pred of item.predictions) {
      rows.push(
        [
          item.name,
          pred.class,
          pred.confidence,
          pred.reasoning || "",
          mode,
        ]
          .map(csvCell)
          .join(","),
      );
    }
  }

  const blob = new Blob([rows.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}
