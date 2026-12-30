// About how many bins there are, and how far they reach on either side of 0 (dispersions)
const BINS = 33;
export const REACH = 4;

// How many of the values are in each bin
export interface Histogram {
  middles: number[];
  counts: number[];
  // Of a bin
  width: number;
}

// The histogram of values about 0, of a dispersion. Of values a step apart, e.g. of counts
// (null: of any), every bin holds as many of them, or some would stand out by those they hold.
export function histogramOf(values: Float32Array, sigma: number, step: number | null): Histogram {
  const about = (2 * REACH * sigma) / BINS;
  const inBin = step ? Math.max(1, Math.round(about / step)) : 1;
  const width = step ? inBin * step : about;
  // The middle of a bin: 0, or, of values a step apart, that of the bin that starts at one
  const middle = step ? values[0] + ((inBin - 1) / 2) * step : 0;
  const first = middle - Math.floor((middle + REACH * sigma) / width) * width;
  const counts = Array<number>(Math.floor((REACH * sigma - first) / width) + 1).fill(0);
  for (const value of values) {
    const bin = Math.round((value - first) / width);
    if (bin >= 0 && bin < counts.length) counts[bin] += 1;
  }
  return { middles: counts.map((_, bin) => first + bin * width), counts, width };
}
