// The values of parameters as the sheets set them (the lens's, the
// galaxy's): their valid ranges as the library writes them, a value
// settled as it is set (wrapped into its period, kept in its valid
// range), and a value dragged, rounded.

// What a value is settled by: the valid range of its parameter, as the
// library writes it (e.g. '[0, inf)'), and its period, if it has one
// (e.g. a position angle)
export interface Bounds {
  range?: string | null;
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

// A valid range as the library writes it (e.g. '[0, inf)', '(0, 90]': a
// round bracket leaves its end out); none given, the whole line
function validRange(range: string | null | undefined): ValidRange {
  const match = range?.match(/^([[(])\s*([^,]+),\s*([^\])]+)([\])])$/);
  const read = (text: string | undefined, infinite: number) => {
    const value = Number(text?.trim().replace(/^(-?)inf$/, '$1Infinity'));
    return Number.isNaN(value) ? infinite : value;
  };
  return {
    min: read(match?.[2], -Infinity),
    max: read(match?.[3], Infinity),
    minExclusive: match?.[1] === '(',
    maxExclusive: match?.[4] === ')',
  };
}

// The ends of a range as the library writes it (see validRange)
export function rangeOf(range: string | null | undefined): [number, number] {
  const { min, max } = validRange(range);
  return [min, max];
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
export function snapStep(span: [number, number]): number {
  return 10 ** Math.floor(Math.log10(Math.abs(span[1] - span[0]) / 1000 || 1e-3));
}

// A value dragged over a span, rounded to its step (see snapStep): a drag
// says no more (a value typed is kept as typed)
export function snap(value: number, span: [number, number]): number {
  const step = snapStep(span);
  return Number((Math.round(value / step) * step).toFixed(Math.max(0, -Math.floor(Math.log10(step)))));
}
