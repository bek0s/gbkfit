// The items of a model evaluated: the arrays of each are of one shape, whose
// axes are in the order of numpy (the last along x).
import type { EvaluatedItem } from '@/shared/api/contract';

/** The pixels of an item along x and y. */
export const pixelsOf = ({ shape }: EvaluatedItem): [nx: number, ny: number] => [
  shape.at(-1)!,
  shape.at(-2)!,
];

/** Whether an item is a cube, and not a map or spectra side by side. */
export const isCube = ({ axes }: EvaluatedItem): boolean => axes.length === 3;

/** Whether an item has two axes, as a map has. */
export const isPlane = ({ axes }: EvaluatedItem): boolean => axes.length === 2;

/** The channels of a cube, or of spectra side by side. */
export const channelsOf = ({ shape }: EvaluatedItem): number => shape[0];
