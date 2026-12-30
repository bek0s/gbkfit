// The samples of a posterior in bins, as its corner plot draws them (see PosteriorView): over
// the middle 99.4% of those of each parameter, which a few far ones would else squeeze.
import { quantile } from '@/shared/lib/series';

/** How many bins a parameter has. */
export const BINS = 28;

/** How many samples each bin has, and the fullest of them, of at least one. */
interface Binned {
  counts: Uint32Array;
  most: number;
}

export interface Corner {
  /** Of each parameter, from its lowest values. */
  histograms: Binned[];
  /**
   * Of each parameter with each of those before it: the values of the one before go along a
   * row of BINS, from the lowest, and its own from row to row.
   */
  pairs: Binned[][];
}

/** The bins of parameters, of the samples of each, which are taken together. */
export function cornerOf(samples: readonly Float64Array[]): Corner {
  const bins = samples.map(binsOf);
  return {
    histograms: bins.map((own) => counted(BINS, own.length, (s) => own[s])),
    pairs: bins.map((own, i) =>
      bins
        .slice(0, i)
        .map((before) =>
          counted(BINS * BINS, own.length, (s) =>
            own[s] === OUTSIDE || before[s] === OUTSIDE ? OUTSIDE : own[s] * BINS + before[s],
          ),
        ),
    ),
  };
}

const OUTSIDE = -1;

// The bin of each sample of a parameter
function binsOf(samples: Float64Array): Int16Array {
  const sorted = Float64Array.from(samples).sort();
  const [low, high] = [quantile(sorted, 0.003), quantile(sorted, 0.997)];
  return Int16Array.from(samples, (value) => {
    const bin = Math.floor(((value - low) / (high - low || 1)) * BINS);
    return bin >= 0 && bin < BINS ? bin : OUTSIDE;
  });
}

function counted(size: number, nsamples: number, binOf: (sample: number) => number): Binned {
  const counts = new Uint32Array(size);
  for (let s = 0; s < nsamples; s++) {
    const bin = binOf(s);
    if (bin !== OUTSIDE) counts[bin]++;
  }
  return { counts, most: Math.max(...counts, 1) };
}
