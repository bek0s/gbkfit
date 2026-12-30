// The scale that the values of a response are shown on: their fraction of its
// peak, or the logarithm of it, which shows its wings. The library makes a
// response sum to 1, to keep the light it spreads, which tells little of its
// shape; a fraction of the peak reads at a glance, 0.5 at its FWHM.
export type ResponseScale = 'linear' | 'log';

// The lowest of the logarithms, where a value below it, or of 0, is too, e.g. one
// beyond the extent that the response is drawn out to
const FLOOR = -5;

interface ScaleKind {
  label: string;
  // What its values are
  values: string;
  limits: [low: number, high: number];
  // The values with a number
  numbers: number[];
  // Half the peak, where the width of a response is its FWHM
  half: number;
  // A response is shown out to its farthest value above this fraction of its
  // peak: far less on a scale whose point is its faint wings
  faintest: number;
}

export const SCALES: Record<ResponseScale, ScaleKind> = {
  linear: {
    label: 'Linear',
    values: 'fraction of the peak',
    limits: [0, 1],
    numbers: [0, 0.5, 1],
    half: 0.5,
    faintest: 1e-3,
  },
  log: {
    label: 'Logarithmic',
    values: 'log₁₀ of the fraction of the peak',
    limits: [FLOOR, 0],
    numbers: [-4, -2, 0],
    half: Math.log10(0.5),
    faintest: 10 ** FLOOR,
  },
};

export function scaled(values: number[], peak: number, scale: ResponseScale): number[] {
  if (!(peak > 0)) return values;
  if (scale === 'linear') return values.map((v) => v / peak);
  return values.map((v) => (v > 0 ? Math.max(FLOOR, Math.log10(v / peak)) : FLOOR));
}

// A value in words
export function fractionText(value: number, peak: number, scale: ResponseScale): string {
  const fraction = peak > 0 ? value / peak : 0;
  if (scale === 'linear') return `${fraction.toFixed(4)} of the peak`;
  return fraction > 10 ** FLOOR
    ? `10^${Math.log10(fraction).toFixed(2)} of the peak`
    : `below 10^${FLOOR} of the peak`;
}
