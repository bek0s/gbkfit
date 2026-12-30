// The edits that a preparation makes to the files of a dataset, as typed. An empty text means no
// edit. Pixels and channels count from 0, as in the views.
import { typedNumber } from './typed';

// The first and the last pixel or channel, both included. An empty text leaves an end open.
export type TypedRange = [string, string];

// The edits of the values of an item: the range of values to keep, and the threshold for outliers
export interface ValueEdits {
  below: string;
  above: string;
  sigma: string;
}

export const NO_VALUE_EDITS: ValueEdits = { below: '', above: '', sigma: '' };

export interface PrepEdits {
  x: TypedRange;
  y: TypedRange;
  channels: TypedRange;
  // The edits by the key of the item
  values: Record<string, ValueEdits>;
  regions: string;
  pixels: string;
  ratio: string;
  minify: boolean;
  pad: string;
  // Whether the errors are made from the noise of each channel. This is for a cube without a file
  // of errors.
  noise: boolean;
  // The dispersion of added Gaussian noise, and the seed of its random numbers. The dispersion is
  // then also the error. This is for a cube or an image without errors, e.g. a simulation without
  // noise.
  added: string;
  seed: string;
}

export const NO_EDITS: PrepEdits = {
  x: ['', ''],
  y: ['', ''],
  channels: ['', ''],
  values: {},
  regions: '',
  pixels: '',
  ratio: '',
  minify: false,
  pad: '',
  noise: false,
  added: '',
  seed: '',
};

// All typed numbers of the edits, for the items with these keys
export function typedIn(edits: PrepEdits, keys: string[]): string[] {
  return [
    ...edits.x,
    ...edits.y,
    ...edits.channels,
    edits.regions,
    edits.pixels,
    edits.ratio,
    edits.pad,
    edits.added,
    edits.seed,
    ...keys.flatMap((key) => Object.values(edits.values[key] ?? NO_VALUE_EDITS)),
  ];
}

// Whether there are edits for the items with these keys
export function hasEdits(edits: PrepEdits, keys: string[]): boolean {
  return typedIn(edits, keys).some((text) => text.trim() !== '') || edits.minify || edits.noise;
}

// A range on an axis with this number of pixels or channels; null for the whole axis
export function typedRangeOf([first, last]: TypedRange, size: number): [number, number] | null {
  if (first.trim() === '' && last.trim() === '') return null;
  return [typedNumber(first) ?? 0, typedNumber(last) ?? size - 1];
}

// The typed range as whole numbers within the axis, in the right order. An empty end stays empty.
export function clampRange([first, last]: TypedRange, size: number): TypedRange {
  const clamp = (text: string) => {
    const number = validOf(text);
    return number === null ? null : Math.min(size - 1, Math.max(0, Math.round(number)));
  };
  const [a, b] = [clamp(first), clamp(last)];
  const [low, high] = a !== null && b !== null && a > b ? [b, a] : [a, b];
  return [low === null ? first : String(low), high === null ? last : String(high)];
}

// The region that a map is cropped to, as x0, x1, y0 and y1, all included; null if it is not
// cropped
export function cropRegion(
  edits: PrepEdits,
  [nx, ny]: number[],
): [number, number, number, number] | null {
  const x = typedRangeOf(edits.x, nx);
  const y = typedRangeOf(edits.y, ny);
  return x || y ? [...(x ?? [0, nx - 1]), ...(y ?? [0, ny - 1])] : null;
}

// The range of values to keep for an item; null for an open end
export function keptValues(edits: PrepEdits, key: string): [number | null, number | null] {
  const { below, above } = edits.values[key] ?? NO_VALUE_EDITS;
  return [validOf(below), validOf(above)];
}

// A typed number; null if the text is empty or not a number
function validOf(text: string): number | null {
  const number = typedNumber(text);
  return Number.isNaN(number) ? null : number;
}
