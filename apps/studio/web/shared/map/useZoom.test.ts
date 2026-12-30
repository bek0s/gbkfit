import { expect, test } from 'vitest';
import { rescale } from './useZoom';

test('a box of a map is the same part of it at another size', () => {
  expect(rescale([10, 19, 0, 49], [100, 50], [200, 100])).toEqual([20, 39, 0, 99]);
  expect(rescale([20, 39, 0, 99], [200, 100], [100, 50])).toEqual([10, 19, 0, 49]);
  expect(rescale([10, 19, 0, 49], [100, 50], [100, 50])).toEqual([10, 19, 0, 49]);
});

test('a box that falls between the pixels of the other size covers all that it touches', () => {
  expect(rescale([1, 1, 3, 4], [10, 10], [15, 15])).toEqual([1, 2, 4, 7]);
  // A box of one pixel stays at least one pixel wide, and stays on the map
  expect(rescale([99, 99, 0, 0], [100, 100], [10, 10])).toEqual([9, 9, 0, 0]);
});
