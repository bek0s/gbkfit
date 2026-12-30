// Values for another number of elements, e.g. after the user has changed the number of rings of a
// disk.
import { isObject } from '@/shared/lib/options';

// The places of the elements of a list, e.g. the radii of rings; null if they are not known
type Radii = number[] | null;

// Resample a list of numbers by linear interpolation. Beyond the ends the first and the last number
// are used. `from` and `to` are the places of the old and of the new values. Without them the
// values are evenly spaced.
export function resample(
  values: number[],
  size: number,
  from: Radii = null,
  to: Radii = null,
): number[] {
  return resampled(values, size, from, to, (a, b, t) => a + t * (b - a));
}

// The property of a parameter for another number of elements. Lists of values and '*' lists are
// resampled. For a single element, the first item of each list is used.
export function resized(
  property: unknown,
  size: number,
  from: Radii = null,
  to: Radii = null,
): unknown {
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

// Resample a list. `between` makes a new item from its two neighbours a and b. t is its place
// between them, from 0 at a to 1 at b.
function resampled<T>(
  items: T[],
  size: number,
  from: Radii,
  to: Radii,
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

// Evenly spaced places from 0 to 1, or 0 for a single one
function evenly(count: number): number[] {
  return Array.from({ length: count }, (_, i) => (count === 1 ? 0 : i / (count - 1)));
}
