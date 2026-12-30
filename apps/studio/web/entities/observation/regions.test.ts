import { expect, test } from 'vitest';
import { onPixels, outlineOf } from './regions';

test('regions on their pixels, and the lines about them', () => {
  const region = [0, 0, -1, 1];
  expect([...onPixels(new Float32Array([5, 6]), region)]).toEqual([5, 5, NaN, 6]);
  const count = (one: number | null) =>
    outlineOf(region, 2, one, (corner) => corner).split('M').length - 1;
  // The region of two pixels has six sides, the region of one pixel has four, and they share one
  // side. Each side is drawn as two halves.
  expect([count(0), count(1), count(null)]).toEqual([12, 8, 18]);
  // The outline of a round region of one pixel goes from the middle of each side to the middle of
  // the next
  expect(outlineOf([0], 1, 0, (corner) => corner, true)).toBe(
    'M0.5 0L0 0.5M0.5 0L1 0.5M0.5 1L0 0.5M0.5 1L1 0.5',
  );
});
