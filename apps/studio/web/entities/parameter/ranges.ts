// How far the values of a parameter go: its valid range, the span of its slider, and its
// limits in a fit.
import { KMS } from '@/shared/lib/units';
import { rangeOf, spanIn } from '@/shared/lib/values';
import type { Param } from './param';

// The ends of the valid range of a parameter
export function validRange(param: Param): [number, number] {
  return rangeOf(param.valid_range);
}

// Where the values of a parameter usually are, by what it is: a period, as values are
// wrapped into it; the reach of its unit, a length within the field of the view; or as far
// from 0 as a few times its default
function usualReach(param: Param, field: number): [number, number] {
  const isNeverNegative = validRange(param)[0] >= 0;
  const about0 = (reach: number): [number, number] => [isNeverNegative ? 0 : -reach, reach];
  const start = param.default ?? 0;
  if (param.period) return [0, param.period];
  if (param.unit === 'deg') return [0, 90];
  if (param.unit === KMS) return param.name.endsWith('vsys') ? [-500, 500] : about0(400);
  if (param.unit === 'arcsec') return about0(field);
  // A logarithm, as log_m: a few decades about its default
  if (/(^|_)log_/.test(param.name)) return [start - 3, start + 3];
  return about0(4 * (Math.abs(start) || 1));
}

// The reach of the slider of a parameter: where its values usually are, never beyond its
// valid range, an end that the range leaves out a step in. Its step is round, about 1/200
// of it.
export function sliderReach(
  param: Param,
  field: number,
): { min: number; max: number; step: number } {
  const [low, high] = validRange(param);
  const [from, to] = usualReach(param, field);
  const lowest = Math.max(low, from);
  const highest = Math.min(high, Math.max(to, lowest + 1e-9));
  const step = 10 ** Math.floor(Math.log10((highest - lowest || 1) / 200));
  const [min, max] = spanIn([lowest, highest], param, step);
  return { min, max, step };
}

// The span of the slider of a parameter at a value: its reach, or up to twice a value
// beyond it. Of a parameter without a unit, as a density, at a value far smaller than its
// reach, it is about the value.
export function naturalSpan(param: Param, value: number, field: number): [number, number] {
  const { min, max } = sliderReach(param, field);
  const [low, high] = validRange(param);
  const size = 2 * Math.abs(value);
  if (size > 0 && size < max / 50 && !param.unit && param.default && !Number.isFinite(high))
    return spanIn([low >= 0 ? 0 : -size, size], param, size / 200);
  return [
    value >= min ? min : Math.max(value > 0 ? value / 2 : -size, low),
    value <= max ? max : Math.min(size, high),
  ];
}

type Limits = [number | null, number | null];

// The limits of a free parameter in a fit, null for none: its own, else the ends of its
// valid range, as the library takes them
export function limitsOf(param: Param, own: Limits): Limits {
  const [low, high] = validRange(param);
  return [
    own[0] ?? (Number.isFinite(low) ? low : null),
    own[1] ?? (Number.isFinite(high) ? high : null),
  ];
}

// The span of the slider of a parameter in a fit: a bit wider than its limits, so that both
// show on it with its value. An end without a limit is as in naturalSpan.
export function limitedSpan(
  param: Param,
  value: number,
  limits: Limits,
  field: number,
): [number, number] {
  const natural = naturalSpan(param, value, field);
  const [low, high] = validRange(param);
  let [from, to] = [limits[0] ?? natural[0], limits[1] ?? natural[1]];
  if (from >= to) {
    const width = natural[1] - natural[0];
    [from, to] = limits[1] === null ? [from, from + width] : [to - width, to];
  }
  const room = 0.2 * (to - from);
  return [
    Math.max(Math.min(limits[0] === null ? from : from - room, value), low),
    Math.min(Math.max(limits[1] === null ? to : to + room, value), high),
  ];
}
