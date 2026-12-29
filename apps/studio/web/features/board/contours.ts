// The contours of the models of a board, over its pictures.
import { contourPath } from '@/shared/lib/contour';
import type { Compared } from './compared';
import type { BoardModel } from './models';

// Their levels: in σ of the data, or without errors, fractions of the
// brightest of the model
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

// Those of each model over a picture of a shape, in its colour (of those of a
// peak, to be told, as it can be of several pictures)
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

// The path of those of a model (see contourPath): of the model over the
// errors of the data, or without them, of the model; kept with it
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
