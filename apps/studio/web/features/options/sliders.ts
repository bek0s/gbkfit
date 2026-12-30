// The spans of the sliders of numbers. A sheet has sliders if its picture follows its values, e.g.
// that of a PSF.
import { rangeOfNumber, type Schema } from '@/entities/library/schema';
import { roundBelow } from '@/shared/lib/numbers';

// The ends and the step of a slider. For a logarithmic slider, the step is a step of log10 of the
// value, so each step is the same fraction of the value.
export interface SliderSpan {
  min: number;
  max: number;
  step: number;
  isLog?: boolean;
}

// A step of about 2%, which gives 400 steps over the 4 decades of a width
const LOG_STEP = 0.01;

// The unit and the slider of widths in velocity, e.g. of an LSF
export const SPEED = 'km/s';
export const SPEEDS: SliderSpan = { min: 0.1, max: 1000, step: LOG_STEP, isLog: true };

// The slider of widths on the sky (arcsec), from a sharp seeing to the beam of a single dish
const WIDTHS: SliderSpan = { min: 0.01, max: 100, step: LOG_STEP, isLog: true };

const ANGLES: SliderSpan = { min: 0, max: 180, step: 1 };

// The sliders of the slope of the wings of a profile. The slope of a Moffat must be above 1.
const SLOPES: SliderSpan = { min: 0.2, max: 8, step: 0.05 };
const STEEP_SLOPES: SliderSpan = { min: 1.05, max: 10, step: 0.05 };

// The slider of a number, chosen by its valid range, then by its unit or its name; null if none of
// these gives a span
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
