import type { Param } from './param';

// Whether a type of prior says something of a parameter: a sine, of an inclination, as of a
// disk seen from anywhere; those of a scale, about zero or over decades, of a quantity that
// is never negative, and no angle
export function priorFits(
  type: string,
  param: Pick<Param, 'title' | 'unit' | 'valid_range'>,
): boolean {
  if (type === 'sine') return param.title === 'Inclination';
  if (['log_uniform', 'half_gauss', 'half_cauchy'].includes(type))
    return param.unit !== 'deg' && (param.valid_range.min ?? -1) >= 0;
  return true;
}
