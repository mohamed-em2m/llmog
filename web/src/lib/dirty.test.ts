import { describe, expect, it } from "vitest";
import { isDirty, snapshot } from "./dirty";

describe("dirty tracking helpers", () => {
  it("compares serialized snapshots", () => {
    const a = snapshot({ mode: "local", port: 8080 });
    const b = snapshot({ mode: "local", port: 8080 });
    const c = snapshot({ mode: "local", port: 8081 });
    expect(a).toBe(b);
    expect(a).not.toBe(c);
    expect(isDirty(a, b)).toBe(false);
    expect(isDirty(c, b)).toBe(true);
  });

  it("treats a null baseline as clean", () => {
    expect(isDirty("{}", null)).toBe(false);
  });

  it("orders object keys deterministically by construction", () => {
    expect(snapshot({ b: 1, a: 2 })).toBe(snapshot({ b: 1, a: 2 }));
  });
});
