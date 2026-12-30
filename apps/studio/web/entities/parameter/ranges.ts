// The ranges of the values of a parameter: its valid range, the span of its slider, and its limits
// in a fit.
import { KMS } from '@/shared/lib/units';
import { rangeOf, spanIn } from '@/shared/lib/values';
import type { Param } from './param';

// The ends of the valid range of a parameter
export function validRange(param: Param): [number, number] {
  return rangeOf(param.valid_range);
}

// The usual range of a parameter. For a parameter with a period it is the period. For a unit such
// as km/s it is a typical range, and for a length it is the field of the view. Otherwise it reaches
// a few times the default from 0.
function usualReach(param: Param, field: number): [number, number] {
  const isNeverNegative = validRange(param)[0] >= 0;
  const about0 = (reach: number): [number, number] => [isNeverNegative ? 0 : -reach, reach];
  const start = param.default ?? 0;
  if (param.period) return [0, param.period];
  if (param.unit === 'deg') return [0, 90];
  if (param.unit === KMS) return param.key === 'vsys' ? [-500, 500] : about0(400);
  if (param.unit === 'arcsec') return about0(field);
  // For a logarithm such as log_m, a few decades around the default
  if (/(^|_)log_/.test(param.name)) return [start - 3, start + 3];
  return about0(4 * (Math.abs(start) || 1));
}

// The range and the step of the slider of a parameter. The range is the usual one, cut to the valid
// range. The slider ends one step before an exclusive end. The step is a power of ten at or below
// 1/200 of the range.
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

// The range of the slider at a value. A value outside the usual range makes the slider longer, up
// to twice the value. A parameter without a unit, e.g. a density, can have a value far smaller than
// its usual range. The slider then goes up to twice the value.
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

// The limits of a free parameter in a fit, null for no limit. A limit that is not given is the end
// of the valid range, as in the library.
export function limitsOf(param: Param, own: Limits): Limits {
  const [low, high] = validRange(param);
  return [
    own[0] ?? (Number.isFinite(low) ? low : null),
    own[1] ?? (Number.isFinite(high) ? high : null),
  ];
}

// The range of the slider in a fit. It is a little longer than the range between the limits, so
// that both limits and the value can be seen. Without a limit it ends as in naturalSpan.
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
