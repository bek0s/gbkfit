// The values of parameters as the sheets set them (the lens's, the
// galaxy's): their valid ranges, a value settled as it is set (wrapped
// into its period, kept in its valid range), and a value dragged,
// rounded.
import type { ValidRange } from '@/shared/api/contract';

// What a value is settled by: the valid range of its parameter, and its
// period, if it has one (e.g. a position angle)
interface Bounds {
  valid_range?: ValidRange | null;
  period?: number | null;
}

// The ends of a valid range (infinite where it has none), and whether each
// is out of it (exclusive)
interface Ends {
  min: number;
  max: number;
  minExclusive: boolean;
  maxExclusive: boolean;
}

// (none given: the whole line)
function endsOf(range: ValidRange | null | undefined): Ends {
  return {
    min: range?.min ?? -Infinity,
    max: range?.max ?? Infinity,
    minExclusive: range?.is_min_exclusive ?? false,
    maxExclusive: range?.is_max_exclusive ?? false,
  };
}

// The ends of a valid range (see endsOf)
export function rangeOf(range: ValidRange | null | undefined): [number, number] {
  const { min, max } = endsOf(range);
  return [min, max];
}

// The values of a valid range in words (e.g. '0 or more', 'above 0, to 90')
export function rangeText(range: ValidRange | null | undefined): string {
  const { min, max, minExclusive, maxExclusive } = endsOf(range);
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
  const { min, max, minExclusive, maxExclusive } = endsOf(bounds.valid_range);
  const above = minExclusive ? value > min : value >= min;
  const below = maxExclusive ? value < max : value <= max;
  return Number.isFinite(value) && above && below;
}

// A value as it is set, by a row or by a handle: wrapped into its period,
// kept in its valid range; none where it would fall on an end the range
// leaves out (e.g. a drag to 0 of '(0, inf)': the value stays as it was)
export function settled(value: number, bounds: Bounds): number | null {
  const [lo, hi] = rangeOf(bounds.valid_range);
  const kept = Math.min(Math.max(wrapped(value, bounds.period), lo), hi);
  return isValid(kept, bounds) ? kept : null;
}

// A value in its period, from 0 to it. The noise of the arithmetic is rounded off, so
// that 294.1 degrees of 180 are 114.1, not 114.10000000000002.
function wrapped(value: number, period: number | null | undefined): number {
  if (!period || (value >= 0 && value < period)) return value;
  return Number((((value % period) + period) % period).toPrecision(12)) % period;
}

// A span of values (e.g. of a slider) cut to a valid range, an end the
// range leaves out moved in by a step (e.g. [0.1, 10] of [0, 10] in
// '(0, inf)', by a step of 0.1): every value in it is one the parameter
// can take, and a fit can try (as its range)
export function spanIn(span: [number, number], bounds: Bounds, step: number): [number, number] {
  const { min, max, minExclusive, maxExclusive } = endsOf(bounds.valid_range);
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
