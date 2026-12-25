import { describe, expect, it } from "vitest";
import { basename, cx, formatBytes, formatDuration, formatTime } from "./format";

describe("format helpers", () => {
  it("joins class names", () => {
    expect(cx("a", false && "b", ["c", null], undefined)).toBe("a c");
  });

  it("formats durations", () => {
    expect(formatDuration(null)).toBe("—");
    expect(formatDuration(undefined)).toBe("—");
    expect(formatDuration(0)).toBe("0s");
    expect(formatDuration(45.9)).toBe("45s");
    expect(formatDuration(125)).toBe("2m 5s");
    expect(formatDuration(3725)).toBe("1h 2m");
  });

  it("formats byte sizes", () => {
    expect(formatBytes(0)).toBe("0 B");
    expect(formatBytes(1023)).toBe("1023 B");
    expect(formatBytes(1024)).toBe("1.0 KB");
    expect(formatBytes(1024 * 1024)).toBe("1.0 MB");
  });

  it("formats timestamps", () => {
    expect(formatTime(null)).toBe("—");
    expect(formatTime(undefined)).toBe("—");
    const out = formatTime(1_700_000_000);
    expect(out).not.toBe("—");
    expect(out.length).toBeGreaterThan(3);
  });

  it("extracts basenames across separators", () => {
    expect(basename("/tmp/foo/bar.png")).toBe("bar.png");
    expect(basename("C:\\images\\cat.jpg")).toBe("cat.jpg");
    expect(basename("plain")).toBe("plain");
  });
});
