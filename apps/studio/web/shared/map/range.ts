// The range of the colours of a map, from its values.

// How the colours span the values: from the low to the high ones, or
// diverging about their median, about 0, or about a value, e.g. the
// systemic velocity of a galaxy
export type Colours = 'sequential' | 'median' | 'zero' | number;

// From the 1st to the 99th percentile of the values; for diverging colours,
// as wide on each side of their middle
export function robustRange(values: Float32Array, colours: Colours): [number, number] {
  const sorted = Array.from(values.filter(Number.isFinite)).sort((a, b) => a - b);
  if (sorted.length === 0) return [0, 1];
  const at = (q: number) => sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))];
  const [low, high] = [at(0.01), at(0.99)];
  if (colours === 'sequential') return [low, high];
  const middle = colours === 'median' ? at(0.5) : colours === 'zero' ? 0 : colours;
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
