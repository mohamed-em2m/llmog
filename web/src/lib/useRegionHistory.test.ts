import { describe, expect, it } from "vitest";
import { boundsFromPoints, makeRegion } from "./useRegionHistory";

describe("region helpers", () => {
  it("normalizes coordinates into an ordered bounding box", () => {
    const region = makeRegion(120, 80, 20, 10);
    expect(region.x1).toBe(20);
    expect(region.y1).toBe(10);
    expect(region.x2).toBe(120);
    expect(region.y2).toBe(80);
    expect(region.kind).toBeUndefined();
  });

  it("preserves region kind and brush points", () => {
    const points = [
      { x: 5, y: 9 },
      { x: 15, y: 2 },
      { x: 10, y: 12 },
    ];
    const region = makeRegion(5, 2, 15, 12, { kind: "brush", points });
    expect(region.kind).toBe("brush");
    expect(region.points).toEqual(points);
    expect(makeRegion(0, 0, 10, 10, { kind: "ellipse" }).kind).toBe("ellipse");
  });

  it("computes bounding boxes from freehand points", () => {
    expect(boundsFromPoints([])).toEqual({ x1: 0, y1: 0, x2: 0, y2: 0 });
    expect(
      boundsFromPoints([
        { x: 3, y: 9 },
        { x: -2, y: 4 },
        { x: 7, y: 1 },
      ]),
    ).toEqual({ x1: -2, y1: 1, x2: 7, y2: 9 });
  });
});
