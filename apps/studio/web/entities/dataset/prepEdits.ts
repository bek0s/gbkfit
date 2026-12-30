// The edits that prep makes of the files of a dataset, as they are typed: blank for none.
// Pixels and channels count from 0, as the map and the spectrum show them.
import { typedNumber } from './typed';

// The first and the last, inclusive; blank for an open end
export type TypedRange = [string, string];

// The edits of the values of an item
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
  // By the key of the item
  values: Record<string, ValueEdits>;
  regions: string;
  pixels: string;
  ratio: string;
  minify: boolean;
  pad: string;
  // Errors from the noise of each channel, of a cube without a file of errors
  noise: boolean;
  // The dispersion of Gaussian noise that is added, which is then the errors, and the seed
  // of its random numbers: of a cube or an image without a file of errors, as a simulation
  // without noise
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

// Every number that edits have a box for, of the items given by their keys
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

// Whether there is any edit of the items given by their keys
export function hasEdits(edits: PrepEdits, keys: string[]): boolean {
  return typedIn(edits, keys).some((text) => text.trim() !== '') || edits.minify || edits.noise;
}

// A range within an axis of a size, null for the whole axis
export function typedRangeOf([first, last]: TypedRange, size: number): [number, number] | null {
  if (first.trim() === '' && last.trim() === '') return null;
  return [typedNumber(first) ?? 0, typedNumber(last) ?? size - 1];
}

// A range made whole numbers within an axis of a size, the first before the last. A blank
// end stays blank.
export function clampRange([first, last]: TypedRange, size: number): TypedRange {
  const clamp = (text: string) => {
    const number = validOf(text);
    return number === null ? null : Math.min(size - 1, Math.max(0, Math.round(number)));
  };
  const [a, b] = [clamp(first), clamp(last)];
  const [low, high] = a !== null && b !== null && a > b ? [b, a] : [a, b];
  return [low === null ? first : String(low), high === null ? last : String(high)];
}

// The region that the pixels of a map are cropped to, as x0, x1, y0, y1, inclusive; null for
// no crop
export function cropRegion(
  edits: PrepEdits,
  [nx, ny]: number[],
): [number, number, number, number] | null {
  const x = typedRangeOf(edits.x, nx);
  const y = typedRangeOf(edits.y, ny);
  return x || y ? [...(x ?? [0, nx - 1]), ...(y ?? [0, ny - 1])] : null;
}

// The values kept of an item, null for an open end
export function keptValues(edits: PrepEdits, key: string): [number | null, number | null] {
  const { below, above } = edits.values[key] ?? NO_VALUE_EDITS;
  return [validOf(below), validOf(above)];
}

// A number typed, null too if it is not a number
function validOf(text: string): number | null {
  const number = typedNumber(text);
  return Number.isNaN(number) ? null : number;
}
