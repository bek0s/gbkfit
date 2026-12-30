// The maps of the sky in the picture of an observation, and the ranges of their colours
import type { SkyFrame } from '@/shared/lib/sky';
import { robustRange, velocityRange, type Colours } from '@/shared/map/range';

export type ColourRange = [low: number, high: number];

export interface SkyMap {
  // ny rows of nx values, with the first row at the bottom
  values: Float32Array;
  nx: number;
  ny: number;
  // The positions of the pixels on the sky
  frame: SkyFrame;
  // The kind of colours, and whether the range of the colours starts at 0. It does so for light,
  // which is not negative. All other maps are of velocities.
  colours: Colours;
  zero: boolean;
  unit: string;
}

// The range of the colours of a map, without outliers; null if the map has no values
export function mapRange(map: SkyMap | undefined): ColourRange | null {
  if (!map || !map.values.some(Number.isFinite)) return null;
  const range = robustRange(map.values, map.colours);
  return map.zero ? [0, Math.max(range[1], 0)] : velocityRange(range);
}

// The range of the colours for light, from 0 to about the brightest value
export const lightRange = (values: Float32Array | undefined): ColourRange | null =>
  values?.some(Number.isFinite) ? [0, Math.max(robustRange(values, 'sequential')[1], 0)] : null;

// The range that covers the ranges of two maps; null if one map has none
export const rangeOfBoth = (a: ColourRange | null, b: ColourRange | null): ColourRange | null =>
  a && b && [Math.min(a[0], b[0]), Math.max(a[1], b[1])];
