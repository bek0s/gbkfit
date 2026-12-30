// The approximate number of bins, and how far they reach on each side of 0 (in dispersions)
const BINS = 33;
export const REACH = 4;

// The number of values in each bin
export interface Histogram {
  middles: number[];
  counts: number[];
  // The width of a bin
  width: number;
}

// The histogram of values around 0 that have the dispersion `sigma`. Some values are always a step
// apart, e.g. counts. Each bin then covers the same number of steps, because a bin that covers more
// steps would stand out. `step` is null for values that can be any number.
export function histogramOf(values: Float32Array, sigma: number, step: number | null): Histogram {
  const about = (2 * REACH * sigma) / BINS;
  const inBin = step ? Math.max(1, Math.round(about / step)) : 1;
  const width = step ? inBin * step : about;
  // The middle of one bin. It is 0 if the values can be any number. With a step, it is the middle
  // of the bin that starts at the first value.
  const middle = step ? values[0] + ((inBin - 1) / 2) * step : 0;
  const first = middle - Math.floor((middle + REACH * sigma) / width) * width;
  const counts = Array<number>(Math.floor((REACH * sigma - first) / width) + 1).fill(0);
  for (const value of values) {
    const bin = Math.round((value - first) / width);
    if (bin >= 0 && bin < counts.length) counts[bin] += 1;
  }
  return { middles: counts.map((_, bin) => first + bin * width), counts, width };
}
