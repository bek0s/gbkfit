// Lists of values, some of which are not known.
export type Value = number | null | undefined;

export const isKnown = (value: Value): value is number => value != null && Number.isFinite(value);

// The lowest and the highest of the values known (null: none is)
export function extentOf(values: Iterable<Value>): [number, number] | null {
  let low = Infinity;
  let high = -Infinity;
  for (const value of values) {
    if (!isKnown(value)) continue;
    if (value < low) low = value;
    if (value > high) high = value;
  }
  return low <= high ? [low, high] : null;
}

// The value at a fraction of a sorted list, 0 to 1
export function quantile(sorted: ArrayLike<number>, fraction: number): number {
  return sorted[Math.min(sorted.length - 1, Math.floor(fraction * sorted.length))];
}

// The index of the value nearest another (null: none is known)
export function nearestIndex(values: readonly Value[], to: number): number | null {
  let nearest: number | null = null;
  let least = Infinity;
  values.forEach((value, i) => {
    if (!isKnown(value) || Math.abs(value - to) >= least) return;
    least = Math.abs(value - to);
    nearest = i;
  });
  return nearest;
}

// The outer edges of the first and the last of evenly spaced bins, by their
// middles, in units of a step
export function edgesOf(middles: number[], step = 1): [number, number] {
  const half = middles.length > 1 ? (middles[1] - middles[0]) / 2 : 0.5;
  return [(middles[0] - half) * step, (middles[middles.length - 1] + half) * step];
}
