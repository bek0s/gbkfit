// The range of values that the colours of a map cover.
import { quantile } from '@/shared/lib/series';

// How the colours cover the values. 'sequential' goes from the low values to the high ones. The
// other colours diverge about the median, about 0, or about a given number, e.g. the systemic
// velocity of a galaxy. If all values are far from the given number, the median is used in its
// place. That happens when the start values of a model are far from the data.
export type Colours = 'sequential' | 'median' | 'zero' | number;

// The range from the 1st to the 99th percentile of the values, so that a few extreme pixels do not
// decide the colours. Diverging colours get the same width on both sides of their middle.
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

// The range for a map of velocities, with at least 1 km/s on each side of the middle. Without this
// limit, a map of nearly equal velocities would show its rounding errors in strong colours.
export function velocityRange([low, high]: [number, number]): [number, number] {
  const middle = (low + high) / 2;
  const half = Math.max(high - middle, 1);
  return [middle - half, middle + half];
}
