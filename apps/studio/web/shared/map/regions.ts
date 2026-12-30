// The statistics of a box of a map, and their text. Only pixels with a value count. The scatter is
// the rms about the mean.
import { readable } from '@/shared/lib/format';
import type { Region } from './pixels';

interface RegionStats {
  count: number;
  sum: number;
  mean: number;
  median: number;
  scatter: number;
  min: number;
  max: number;
}

// The statistics of a box of values; null if no pixel of the box has a value. The values are ny
// rows of nx, the row y = 0 first.
export function regionStats(
  values: ArrayLike<number>,
  nx: number,
  [x0, x1, y0, y1]: Region,
): RegionStats | null {
  const found: number[] = [];
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const value = values[y * nx + x];
      if (Number.isFinite(value)) found.push(value);
    }
  }
  if (found.length === 0) return null;
  found.sort((a, b) => a - b);
  const sum = found.reduce((total, value) => total + value, 0);
  const mean = sum / found.length;
  const scatter = Math.sqrt(
    found.reduce((total, value) => total + (value - mean) ** 2, 0) / found.length,
  );
  const half = found.length >> 1;
  const median = found.length % 2 ? found[half] : (found[half - 1] + found[half]) / 2;
  return {
    count: found.length,
    sum,
    mean,
    median,
    scatter,
    min: found[0],
    max: found[found.length - 1],
  };
}

// The text of the statistics of a box of `pixels` pixels. If some pixels have no value, the text
// says how many have one.
export function statsText(stats: RegionStats | null, unit: string, pixels: number): string {
  if (stats === null) return 'no values';
  const of = (value: number) => readable(value, 3);
  const some = stats.count < pixels ? ` (of ${stats.count} px with a value)` : '';
  return `mean ${of(stats.mean)} · median ${of(stats.median)} · σ ${of(stats.scatter)}${unit ? ` ${unit}` : ''}${some}`;
}
