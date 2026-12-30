// What a response, a PSF or an LSF, is drawn on. It has no pixels or channels
// of its own: an observation draws it on those of its data.
export type Family = 'psf' | 'lsf';

export const GRID_WORDS: Record<Family, { size: string; parts: string }> = {
  psf: { size: 'Pixel size', parts: 'pixels' },
  lsf: { size: 'Channel width', parts: 'channels' },
};

// The size of the pixels under a PSF, along x and y (arcsec), or the width of
// the channels under an LSF, alone; null: the fine ones of its own scale
export type GridStep = number[] | null;

export const stepPair = (step: GridStep): [number, number] | null =>
  step === null ? null : [step[0], step[1] ?? step[0]];

export const stepWidth = (step: GridStep): number | null => (step === null ? null : step[0]);

// A piece of the project whose data it is drawn on
export interface GridSource {
  source: 'dataset' | 'observation';
  name: string;
}

// What is chosen to draw it on: its own scale, a size as it is typed, which is
// x alone of an LSF, or the data of a piece
export type DrawnOn = { source: 'own' } | { source: 'typed'; x: string; y: string } | GridSource;

// The size typed, null while it is not one
export function typedStep(x: string, y: string, family: Family): GridStep {
  const [a, b] = [Number(x), Number(y)];
  if (!(a > 0)) return null;
  if (family === 'lsf') return [a];
  return b > 0 ? [a, b] : null;
}
