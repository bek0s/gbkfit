// The contours of the models of a board, drawn over its pictures
import { contourPath } from '@/shared/lib/contour';
import type { Compared } from './compared';
import type { BoardModel } from './models';

// The levels of the contours are in σ of the data. For data without errors, they are fractions of
// the peak of the model.
const SIGMA_LEVELS = [3, 6, 12, 24];
const PEAK_LEVELS = [1 / 16, 1 / 8, 1 / 4, 1 / 2];

export function levelsText(hasErrors: boolean): string {
  return hasErrors
    ? `at ${SIGMA_LEVELS.join(', ')}σ of the data`
    : `at ${PEAK_LEVELS.map((level) => `1/${1 / level}`).join(', ')} of its brightest`;
}

type Shape = [ny: number, nx: number];

export interface ModelContours {
  key: string;
  colour: string;
  // In the pixels of the picture (see contourPath)
  path: string;
}

// The contours of each model, in its colour. The caller gives the peak of a model, as it can be the
// peak over several pictures.
export function contoursOf<T extends { values: Float32Array }>(
  models: BoardModel[],
  { error, models: compared }: Compared<T>,
  shapeOf: (one: T) => Shape,
  peakOf: (one: T, model: number) => number,
): ModelContours[] {
  return models.map(({ key, colour }, m) => {
    const one = compared[m]?.model;
    const path = one ? pathOf(one.values, error?.values, shapeOf(one), peakOf(one, m)) : '';
    return { key, colour, path };
  });
}

const paths = new WeakMap<Float32Array, { of: Float32Array | number; path: string }>();

// The path of the contours of a model (see contourPath). It is kept with the values of the model.
// With errors, the contours are those of the model divided by the errors.
function pathOf(
  model: Float32Array,
  error: Float32Array | undefined,
  [ny, nx]: Shape,
  peak: number,
): string {
  if (model.length !== nx * ny) return '';
  const of = error ?? peak;
  const kept = paths.get(model);
  if (kept?.of === of) return kept.path;
  const rows = Array.from({ length: ny }, (_, j) =>
    Array.from({ length: nx }, (_, i) => {
      const value = model[j * nx + i];
      const sigma = error?.[j * nx + i];
      return error ? (sigma && Number.isFinite(sigma) ? value / sigma : 0) : value;
    }),
  );
  const levels = error ? SIGMA_LEVELS : peak > 0 ? PEAK_LEVELS.map((level) => level * peak) : [];
  const path = levels.map((level) => contourPath(rows, level)).join('');
  paths.set(model, { of, path });
  return path;
}
