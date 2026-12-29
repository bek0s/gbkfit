// The values of a parameter for another number of elements, as where a disk is given more
// rings.
import { isObject } from '@/entities/library/schema';

// Numbers at a number of places, linearly between those of a list, whose end values hold
// beyond its ends. The places are given for both, as the radii of rings, or else even.
export function resample(values: number[], size: number, from?: number[], to?: number[]): number[] {
  return resampled(values, size, from, to, (a, b, t) => a + t * (b - a));
}

// A property at another number of elements: its list of values or of free elements, or its
// '*' lists. Of one element it takes the first of each.
export function resized(property: unknown, size: number, from?: number[], to?: number[]): unknown {
  const fit = (list: unknown[]): unknown[] => {
    if (list.length === size) return list;
    return list.every((v) => typeof v === 'number')
      ? resample(list, size, from, to)
      : resampled(list, size, from, to, (a, b, t) => (t < 0.5 ? a : b));
  };
  if (Array.isArray(property)) return size === 1 ? property[0] : fit(property);
  if (!isObject(property)) return property;
  return Object.fromEntries(
    Object.entries(property).map(([key, option]) => {
      if (!key.startsWith('*') || !Array.isArray(option)) return [key, option];
      return size === 1 ? [key.slice(1), option[0]] : [key, fit(option)];
    }),
  );
}

// The items at a number of places, each made of the two of the list beside it, and how far
// it is from the first to the second, from 0 to 1
function resampled<T>(
  items: T[],
  size: number,
  from: number[] | undefined,
  to: number[] | undefined,
  between: (a: T, b: T, t: number) => T,
): T[] {
  const n = items.length;
  if (n === 0 || size <= 0) return [];
  const areGiven = from?.length === n && to?.length === size;
  const before = areGiven ? from : evenly(n);
  const after = areGiven ? to : evenly(size);
  return after.map((x) => {
    const next = before.findIndex((place) => place >= x);
    if (next < 0) return items[n - 1];
    if (next === 0 || before[next] === x) return items[next];
    const [a, b] = [before[next - 1], before[next]];
    return between(items[next - 1], items[next], (x - a) / (b - a));
  });
}

// Places from 0 to 1, or 0 of only one
function evenly(count: number): number[] {
  return Array.from({ length: count }, (_, i) => (count === 1 ? 0 : i / (count - 1)));
}
