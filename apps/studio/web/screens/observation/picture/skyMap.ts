// The maps of the sky in the picture of an observation, and their colours.
import type { SkyFrame } from '@/shared/lib/sky';
import { robustRange, velocityRange, type Colours } from '@/shared/map/range';

export type Range = [low: number, high: number];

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
export function mapRange(map: SkyMap | undefined): Range | null {
  if (!map || !map.values.some(Number.isFinite)) return null;
  const range = robustRange(map.values, map.colours);
  return map.zero ? [0, Math.max(range[1], 0)] : velocityRange(range);
}

// That of light: from 0 to about its brightest
export const lightRange = (values: Float32Array | undefined): Range | null =>
  values?.some(Number.isFinite) ? [0, Math.max(robustRange(values, 'sequential')[1], 0)] : null;

// That of two maps on one scale
export const rangeOfBoth = (a: Range | null, b: Range | null): Range | null =>
  a && b && [Math.min(a[0], b[0]), Math.max(a[1], b[1])];

// The light of a model has no edge: that of an exponential disk, e.g., reaches
// beyond its last ring. Where it is below this fraction of the brightest pixel, no
// velocity nor dispersion is shown.
export const FAINT = 0.01;

// The values of a map where the light is above a fraction of the brightest, NaN
// elsewhere; all of them while the light is not known
export function whereBright(
  values: Float32Array,
  light: Float32Array | undefined,
  fraction: number,
): Float32Array {
  if (!light) return values;
  let peak = 0;
  for (const v of light) if (Number.isFinite(v) && v > peak) peak = v;
  return values.map((v, i) => (Number.isFinite(light[i]) && light[i] > fraction * peak ? v : NaN));
}
