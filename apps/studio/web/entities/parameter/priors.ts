import type { Param } from './param';

// Whether a type of prior makes sense for a parameter. A sine is for an inclination, because disks
// are seen from all directions. Priors for a scale, around zero or over decades, are for a quantity
// that is never negative and is not an angle.
export function priorFits(
  type: string,
  param: Pick<Param, 'key' | 'unit' | 'valid_range'>,
): boolean {
  if (type === 'sine') return param.key === 'incl';
  if (['log_uniform', 'half_gauss', 'half_cauchy'].includes(type))
    return param.unit !== 'deg' && (param.valid_range.min ?? -1) >= 0;
  return true;
}
