// The range of the colours of a map, from its values.
import { quantile } from '@/shared/lib/series';

// How the colours span the values: from the low to the high ones, or
// diverging about their median, about 0, or about a value, e.g. the
// systemic velocity of a galaxy, unless they are all far from it, as
// those of a model at starts far from the data
export type Colours = 'sequential' | 'median' | 'zero' | number;

// From the 1st to the 99th percentile of the values; for diverging colours,
// as wide on each side of their middle
export function robustRange(values: Float32Array, colours: Colours): [number, number] {
  const sorted = values.filter(Number.isFinite).sort();
  if (sorted.length === 0) return [0, 1];
  const [low, high] = [quantile(sorted, 0.01), quantile(sorted, 0.99)];
  if (colours === 'sequential') return [low, high];
  const isFar =
    typeof colours === 'number' &&
    (colours <= low - (high - low) || colours >= high + (high - low));
  const middle =
    colours === 'zero' ? 0 : colours === 'median' || isFar ? quantile(sorted, 0.5) : colours;
  const half = Math.max(middle - low, high - middle) || 1;
  return [middle - half, middle + half];
}

// At least 1 km/s on each side of the middle: else the noise of velocities
// that are all but equal would take all the colours
export function velocityRange([low, high]: [number, number]): [number, number] {
  const middle = (low + high) / 2;
  const half = Math.max(high - middle, 1);
  return [middle - half, middle + half];
}
