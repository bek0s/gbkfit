// The sliders of numbers, in a sheet whose picture follows them, e.g. that of a
// PSF.
import { rangeOfNumber, type Schema } from '@/entities/library/schema';
import { roundBelow } from '@/shared/lib/numbers';

// From min to max by step: of a logarithmic one, the step is that of the
// logarithm of the value, so that each is the same fraction of it
export interface SliderSpan {
  min: number;
  max: number;
  step: number;
  isLog?: boolean;
}

// About 2% of the value: 400 steps over the 4 decades of a width
const LOG_STEP = 0.01;

// The widths in velocity, e.g. of an LSF, and their unit
export const SPEED = 'km/s';
export const SPEEDS: SliderSpan = { min: 0.1, max: 1000, step: LOG_STEP, isLog: true };

// The widths on the sky, from a fine seeing to the beam of a single dish (arcsec)
const WIDTHS: SliderSpan = { min: 0.01, max: 100, step: LOG_STEP, isLog: true };

const ANGLES: SliderSpan = { min: 0, max: 180, step: 1 };

// The slopes of the wings of a profile, of a Moffat above 1
const SLOPES: SliderSpan = { min: 0.2, max: 8, step: 0.05 };
const STEEP_SLOPES: SliderSpan = { min: 1.05, max: 10, step: 0.05 };

// The slider of an option that is a number, by its range, its unit or its name:
// null of one that has no ends of its own and is none of the above
export function sliderOf(name: string, node: Schema, number: Schema): SliderSpan | null {
  const {
    min,
    max,
    is_min_exclusive: isMinExclusive,
    is_max_exclusive: isMaxExclusive,
  } = rangeOfNumber(number);
  if (min !== null && max !== null) {
    const step = roundBelow((max - min) / 100);
    return { min: isMinExclusive ? min + step : min, max: isMaxExclusive ? max - step : max, step };
  }
  if (node.unit === 'deg') return ANGLES;
  if (name === 'beta') return min === 1 ? STEEP_SLOPES : SLOPES;
  if (min !== 0) return null;
  if (node.unit === 'arcsec') return WIDTHS;
  return node.unit === SPEED ? SPEEDS : null;
}
