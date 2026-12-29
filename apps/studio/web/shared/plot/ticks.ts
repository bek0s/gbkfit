// The round numbers of an axis.
import { readable } from '@/shared/lib/format';

// From a low to a high, about count of them, and two at least, as one tells
// no scale
const MOST_TRIES = 8;

export function ticks(low: number, high: number, count: number): number[] {
  const span = high - low || 1;
  const raw = span / count;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= raw) ?? 10 * power;
  const result = [];
  for (let t = Math.ceil(low / step) * step; t <= high + 1e-9 * span; t += step)
    result.push(Math.abs(t) < 1e-9 * step ? 0 : t);
  return result.length < 2 && count < MOST_TRIES ? ticks(low, high, count + 1) : result;
}

// One of the ticks of an axis as text: to as many digits as tell them apart,
// 3 at least, e.g. 1425 of 1400, 1425, 1450
export function tickText(value: number, all: number[]): string {
  const size = (v: number) => Math.floor(Math.log10(Math.abs(v)));
  const largest = Math.max(...all.map(Math.abs));
  const digits = all.length > 1 && largest > 0 ? size(largest) - size(all[1] - all[0]) + 2 : 3;
  return readable(value, Math.max(3, digits));
}
