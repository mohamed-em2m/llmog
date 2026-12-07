import { useCallback, useRef, useState } from "react";

export interface Region {
  id: string;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

let counter = 1;
export function makeRegion(x1: number, y1: number, x2: number, y2: number): Region {
  const nx1 = Math.min(x1, x2);
  const ny1 = Math.min(y1, y2);
  const nx2 = Math.max(x1, x2);
  const ny2 = Math.max(y1, y2);
  return { id: `r${counter++}`, x1: nx1, y1: ny1, x2: nx2, y2: ny2 };
}

export function useRegionHistory() {
  const [regions, setRegions] = useState<Region[]>([]);
  const past = useRef<Region[][]>([]);
  const future = useRef<Region[][]>([]);
  const current = useRef<Region[]>([]);
  current.current = regions;

  const commit = useCallback((next: Region[]) => {
    past.current = [...past.current.slice(-59), current.current];
    future.current = [];
    setRegions(next);
  }, []);

  const add = useCallback(
    (region: Region) => {
      commit([...current.current, region]);
    },
    [commit],
  );

  const remove = useCallback(
    (id: string) => {
      commit(current.current.filter((r) => r.id !== id));
    },
    [commit],
  );

  const clear = useCallback(() => {
    if (current.current.length) commit([]);
  }, [commit]);

  const undo = useCallback(() => {
    if (!past.current.length) return;
    const prev = past.current[past.current.length - 1];
    past.current = past.current.slice(0, -1);
    future.current = [current.current, ...future.current];
    setRegions(prev);
  }, []);

  const redo = useCallback(() => {
    if (!future.current.length) return;
    const next = future.current[0];
    future.current = future.current.slice(1);
    past.current = [...past.current, current.current];
    setRegions(next);
  }, []);

  const reset = useCallback(() => {
    past.current = [];
    future.current = [];
    setRegions([]);
  }, []);

  return {
    regions,
    add,
    remove,
    clear,
    undo,
    redo,
    reset,
    setRegions,
    canUndo: past.current.length > 0,
    canRedo: future.current.length > 0,
  };
}
