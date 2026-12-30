// Lists of values in which some values may not be known.
export type Value = number | null | undefined;

export const isKnown = (value: Value): value is number => value != null && Number.isFinite(value);

// The lowest and the highest of the known values; null if no value is known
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

// The value at a fraction, from 0 to 1, of the length of a sorted list
export function quantile(sorted: ArrayLike<number>, fraction: number): number {
  return sorted[Math.min(sorted.length - 1, Math.floor(fraction * sorted.length))];
}

// The index of the known value nearest to a number; null if no value is known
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

// The outer edges of a row of evenly spaced bins, from the middles of the bins. `step` multiplies
// the edges, e.g. to turn pixels into arcsec.
export function edgesOf(middles: number[], step = 1): [number, number] {
  const half = middles.length > 1 ? (middles[1] - middles[0]) / 2 : 0.5;
  return [(middles[0] - half) * step, (middles[middles.length - 1] + half) * step];
}
