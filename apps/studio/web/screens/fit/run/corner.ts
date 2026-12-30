// The bins of the samples of a posterior, as its corner plot draws them (see PosteriorView). They
// cover the middle 99.4% of the samples of each parameter. Otherwise a few far samples would
// squeeze the rest into a few bins.
import { quantile } from '@/shared/lib/series';

/** The number of bins of a parameter */
export const BINS = 28;

/** The number of samples in each bin, and the number in the fullest bin, at least 1 */
interface Binned {
  counts: Uint32Array;
  most: number;
}

export interface Corner {
  /** One for each parameter, from its lowest values to its highest */
  histograms: Binned[];
  /**
   * One for each parameter and each parameter before it. A row of BINS has the values of the
   * parameter before, from the lowest. The rows go through the values of the parameter itself.
   */
  pairs: Binned[][];
}

/**
 * The histograms and the pairs of the samples of parameters. Samples at the same index belong
 * together.
 */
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
