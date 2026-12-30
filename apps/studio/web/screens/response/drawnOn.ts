// The pixels or channels that a response is drawn on. A response, i.e. a PSF or an LSF, has none of
// its own: a model draws it on the pixels or channels of the data.
export type Family = 'psf' | 'lsf';

export const GRID_WORDS: Record<Family, { size: string; parts: string }> = {
  psf: { size: 'Pixel size', parts: 'pixels' },
  lsf: { size: 'Channel width', parts: 'channels' },
};

// The size of the pixels of a PSF along x and y (arcsec), or a list with only the width of the
// channels of an LSF. null for the fine pixels or channels that the server chooses.
export type GridStep = number[] | null;

export const stepPair = (step: GridStep): [number, number] | null =>
  step === null ? null : [step[0], step[1] ?? step[0]];

export const stepWidth = (step: GridStep): number | null => (step === null ? null : step[0]);

// A piece of the project that gives the pixels or channels of its data
export interface GridSource {
  source: 'dataset' | 'observation';
  name: string;
}

// The choice of the user: fine pixels or channels, a typed size, or the data of a piece. The typed
// size of an LSF is only in `x`.
export type DrawnOn = { source: 'own' } | { source: 'typed'; x: string; y: string } | GridSource;

// The typed size; null if the text is not a valid size
export function typedStep(x: string, y: string, family: Family): GridStep {
  const [a, b] = [Number(x), Number(y)];
  if (!(a > 0)) return null;
  if (family === 'lsf') return [a];
  return b > 0 ? [a, b] : null;
}
