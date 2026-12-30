// The scale of the values of a response: the fraction of the peak, or its logarithm, which shows
// the wings. The library gives values whose sum is 1, so that a response keeps the light. They say
// little about the shape. A fraction of the peak is easy to read, and is 0.5 at the FWHM.
export type ResponseScale = 'linear' | 'log';

// The lowest logarithm that is shown. Lower values are shown at this level too, and also values of
// 0, e.g. where the response is not drawn any more.
const FLOOR = -5;

interface ScaleKind {
  label: string;
  // The name of the values
  values: string;
  limits: [low: number, high: number];
  // The values that have a number on the axis
  numbers: number[];
  // The value at half the peak, where the FWHM is measured
  half: number;
  // A response is shown as far as its values are above this fraction of the peak. The fraction is
  // much smaller on the logarithmic scale, which is there to show the faint wings.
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

// The text for a value
export function fractionText(value: number, peak: number, scale: ResponseScale): string {
  const fraction = peak > 0 ? value / peak : 0;
  if (scale === 'linear') return `${fraction.toFixed(4)} of the peak`;
  return fraction > 10 ** FLOOR
    ? `10^${Math.log10(fraction).toFixed(2)} of the peak`
    : `below 10^${FLOOR} of the peak`;
}
