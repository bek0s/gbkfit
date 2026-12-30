// The values of parameters as the user sets them in a sheet: whether a value is valid, how a new
// value is brought into its valid range and its period, and how a dragged value is rounded.
import type { ValidRange } from '@/shared/api/contract';

// What limits the value of a parameter. Only some parameters have a period, e.g. a position angle.
interface Bounds {
  valid_range?: ValidRange | null;
  period?: number | null;
}

// The ends of a valid range, infinite where the range has no end. An exclusive end is not itself a
// valid value.
interface Ends {
  min: number;
  max: number;
  minExclusive: boolean;
  maxExclusive: boolean;
}

// Without a valid range, every number is valid
function endsOf(range: ValidRange | null | undefined): Ends {
  return {
    min: range?.min ?? -Infinity,
    max: range?.max ?? Infinity,
    minExclusive: range?.is_min_exclusive ?? false,
    maxExclusive: range?.is_max_exclusive ?? false,
  };
}

// The two ends of a valid range, infinite where the range has no end
export function rangeOf(range: ValidRange | null | undefined): [number, number] {
  const { min, max } = endsOf(range);
  return [min, max];
}

// A valid range in words, e.g. '0 or more' or 'above 0, to 90'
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

// Whether a parameter can take a value. An exclusive end of the valid range cannot be taken, e.g.
// the 0 of '(0, inf)'.
export function isValid(value: number, bounds: Bounds): boolean {
  const { min, max, minExclusive, maxExclusive } = endsOf(bounds.valid_range);
  const above = minExclusive ? value > min : value >= min;
  const below = maxExclusive ? value < max : value <= max;
  return Number.isFinite(value) && above && below;
}

// The value that a row or a handle sets: the given value, wrapped into the period and moved into
// the valid range. Returns null if the value would land on an exclusive end, e.g. a drag to 0 in
// '(0, inf)'. The parameter then keeps the value that it had.
export function settled(value: number, bounds: Bounds): number | null {
  const [lo, hi] = rangeOf(bounds.valid_range);
  const kept = Math.min(Math.max(wrapped(value, bounds.period), lo), hi);
  return isValid(kept, bounds) ? kept : null;
}

// The value within a period, from 0 up to the period. The result is rounded to remove rounding
// errors, so that 294.1 degrees with a period of 180 become 114.1 and not 114.10000000000002.
function wrapped(value: number, period: number | null | undefined): number {
  if (!period || (value >= 0 && value < period)) return value;
  return Number((((value % period) + period) % period).toPrecision(12)) % period;
}

// The part of a span, e.g. of a slider, that lies in the valid range. At an exclusive end the span
// stops one step earlier, e.g. [0, 10] becomes [0.1, 10] for '(0, inf)' and a step of 0.1. The
// parameter can then take every value in the span.
export function spanIn(span: [number, number], bounds: Bounds, step: number): [number, number] {
  const { min, max, minExclusive, maxExclusive } = endsOf(bounds.valid_range);
  const lo = Math.max(span[0], min);
  const hi = Math.min(span[1], max);
  return [lo === min && minExclusive ? lo + step : lo, hi === max && maxExclusive ? hi - step : hi];
}

// The step of a drag over a span: the power of ten at or below a thousandth of the span, e.g. 0.001
// for a redshift from 0 to 4
function snapStep(span: [number, number]): number {
  return 10 ** Math.floor(Math.log10(Math.abs(span[1] - span[0]) / 1000 || 1e-3));
}

// A value that is dragged over a span, rounded to the step of the drag. The pointer is not more
// precise than that. A typed value is not rounded.
export function snap(value: number, span: [number, number]): number {
  const step = snapStep(span);
  return Number(
    (Math.round(value / step) * step).toFixed(Math.max(0, -Math.floor(Math.log10(step)))),
  );
}
