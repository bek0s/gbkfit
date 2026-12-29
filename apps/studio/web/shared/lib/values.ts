// The values of parameters as the sheets set them (the lens's, the
// galaxy's): their valid ranges, a value settled as it is set (wrapped
// into its period, kept in its valid range), and a value dragged,
// rounded.
import type { RangeInfo } from '@/shared/api/contract';

// What a value is settled by: the valid range of its parameter (see the
// server's RangeInfo), and its period, if it has one (e.g. a position
// angle)
interface Bounds {
  range?: RangeInfo | null;
  period?: number | null;
}

// A valid range, as the library's ValidRange: its ends (infinite where
// it has none), and whether each is out of it (exclusive)
interface ValidRange {
  min: number;
  max: number;
  minExclusive: boolean;
  maxExclusive: boolean;
}

// A valid range of the server, its ends infinite where it has none;
// none given, the whole line
function validRange(range: RangeInfo | null | undefined): ValidRange {
  return {
    min: range?.min ?? -Infinity,
    max: range?.max ?? Infinity,
    minExclusive: range?.min_exclusive ?? false,
    maxExclusive: range?.max_exclusive ?? false,
  };
}

// The ends of a valid range (see validRange)
export function rangeOf(range: RangeInfo | null | undefined): [number, number] {
  const { min, max } = validRange(range);
  return [min, max];
}

// The values of a valid range in words (e.g. '0 or more', 'above 0, to 90')
export function rangeText(range: RangeInfo | null | undefined): string {
  const { min, max, minExclusive, maxExclusive } = validRange(range);
  const [from, to] = [Number.isFinite(min), Number.isFinite(max)];
  if (from && to)
    return minExclusive || maxExclusive
      ? `${minExclusive ? 'above' : 'from'} ${min}, ${maxExclusive ? 'below' : 'to'} ${max}`
      : `${min} to ${max}`;
  if (from) return minExclusive ? `above ${min}` : `${min} or more`;
  if (to) return maxExclusive ? `below ${max}` : `${max} or less`;
  return 'any number';
}

// Whether a value is one a parameter can take (in its valid range, off
// an end the range leaves out: e.g. not 0 of '(0, inf)')
export function isValid(value: number, bounds: Bounds): boolean {
  const { min, max, minExclusive, maxExclusive } = validRange(bounds.range);
  const above = minExclusive ? value > min : value >= min;
  const below = maxExclusive ? value < max : value <= max;
  return Number.isFinite(value) && above && below;
}

// A value as it is set, by a row or by a handle: wrapped into its period,
// kept in its valid range; none where it would fall on an end the range
// leaves out (e.g. a drag to 0 of '(0, inf)': the value stays as it was)
export function settled(value: number, bounds: Bounds): number | null {
  const { period } = bounds;
  const wrapped = period ? ((value % period) + period) % period : value;
  const [lo, hi] = rangeOf(bounds.range);
  const kept = Math.min(Math.max(wrapped, lo), hi);
  return isValid(kept, bounds) ? kept : null;
}

// A span of values (e.g. of a slider) cut to a valid range, an end the
// range leaves out moved in by a step (e.g. [0.1, 10] of [0, 10] in
// '(0, inf)', by a step of 0.1): every value in it is one the parameter
// can take, and a fit can try (as its range)
export function spanIn(span: [number, number], bounds: Bounds, step: number): [number, number] {
  const { min, max, minExclusive, maxExclusive } = validRange(bounds.range);
  const lo = Math.max(span[0], min);
  const hi = Math.min(span[1], max);
  return [lo === min && minExclusive ? lo + step : lo, hi === max && maxExclusive ? hi - step : hi];
}

// The step of a drag over a span: a thousandth of the span, a power of
// ten (e.g. 0.001 of a redshift over 0 to 4)
function snapStep(span: [number, number]): number {
  return 10 ** Math.floor(Math.log10(Math.abs(span[1] - span[0]) / 1000 || 1e-3));
}

// A value dragged over a span, rounded to its step (see snapStep): a drag
// says no more (a value typed is kept as typed)
export function snap(value: number, span: [number, number]): number {
  const step = snapStep(span);
  return Number(
    (Math.round(value / step) * step).toFixed(Math.max(0, -Math.floor(Math.log10(step)))),
  );
}
