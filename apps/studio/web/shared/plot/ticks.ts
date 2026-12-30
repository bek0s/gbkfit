// The round numbers along an axis.
import { readable } from '@/shared/lib/format';
import { stepAbove } from '@/shared/lib/numbers';

// At least two ticks are returned, because one tick shows no scale. So `ticks` tries again with a
// higher count, up to this one.
const MOST_TRIES = 8;

// Round values from `low` to `high`, about `count` of them
export function ticks(low: number, high: number, count: number): number[] {
  const span = high - low || 1;
  const step = stepAbove(span / count);
  const result = [];
  for (let t = Math.ceil(low / step) * step; t <= high + 1e-9 * span; t += step)
    result.push(Math.abs(t) < 1e-9 * step ? 0 : t);
  return result.length < 2 && count < MOST_TRIES ? ticks(low, high, count + 1) : result;
}

// The text of a tick, with enough digits to tell it from the other ticks and with at least 3, e.g.
// 1425 among 1400, 1425 and 1450
export function tickText(value: number, all: number[]): string {
  const size = (v: number) => Math.floor(Math.log10(Math.abs(v)));
  const largest = Math.max(...all.map(Math.abs));
  const digits = all.length > 1 && largest > 0 ? size(largest) - size(all[1] - all[0]) + 2 : 3;
  return readable(value, Math.max(3, digits));
}
