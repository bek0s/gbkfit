// The items of an evaluated model. All arrays of an item have the same shape. The axes are in the
// order of numpy, so the last one is x.
import type { EvaluatedItem } from '@/shared/api/contract';

/** The number of pixels of an item along x and y. */
export const pixelsOf = ({ shape }: EvaluatedItem): [nx: number, ny: number] => [
  shape.at(-1)!,
  shape.at(-2)!,
];

/** Whether an item is a cube. Maps and spectra side by side are not. */
export const isCube = ({ axes }: EvaluatedItem): boolean => axes.length === 3;

/** Whether an item has two axes, as a map does. */
export const isPlane = ({ axes }: EvaluatedItem): boolean => axes.length === 2;

/** The number of channels of a cube, or of spectra side by side. */
export const channelsOf = ({ shape }: EvaluatedItem): number => shape[0];
