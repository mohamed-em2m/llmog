/** JSON snapshot helpers for dirty-state tracking of draft settings. */

export function snapshot(value: unknown): string {
  return JSON.stringify(value);
}

export function isDirty(current: string, baseline: string | null): boolean {
  if (baseline === null) return false;
  return current !== baseline;
}
