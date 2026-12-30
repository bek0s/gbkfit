// The maps of the sky in the picture of an observation, and their colours.
import type { SkyFrame } from '@/shared/lib/sky';
import { robustRange, velocityRange, type Colours } from '@/shared/map/range';

export type ColourRange = [low: number, high: number];

export interface SkyMap {
  // ny rows of nx, the first at the bottom
  values: Float32Array;
  nx: number;
  ny: number;
  // Its pixels on the sky
  frame: SkyFrame;
  // How its colours span its values, and whether they start at 0, as those of
  // light do, which is not negative; the others are of velocities
  colours: Colours;
  zero: boolean;
  unit: string;
}

// The range of the colours of a map: the robust range of its values; null of a map
// without values
export function mapRange(map: SkyMap | undefined): ColourRange | null {
  if (!map || !map.values.some(Number.isFinite)) return null;
  const range = robustRange(map.values, map.colours);
  return map.zero ? [0, Math.max(range[1], 0)] : velocityRange(range);
}

// That of light: from 0 to about its brightest
export const lightRange = (values: Float32Array | undefined): ColourRange | null =>
  values?.some(Number.isFinite) ? [0, Math.max(robustRange(values, 'sequential')[1], 0)] : null;

// That of two maps on one scale
export const rangeOfBoth = (a: ColourRange | null, b: ColourRange | null): ColourRange | null =>
  a && b && [Math.min(a[0], b[0]), Math.max(a[1], b[1])];
