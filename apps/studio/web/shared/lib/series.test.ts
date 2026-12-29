import { expect, test } from 'vitest';
import { extentOf, nearestIndex } from './series';

test('the extent of a list is of the values it knows', () => {
  expect(extentOf([null, 3, NaN, -1, undefined])).toEqual([-1, 3]);
  expect(extentOf([5])).toEqual([5, 5]);
  expect(extentOf([null, NaN])).toBeNull();
});

test('the nearest value is one that is known, the first of two as near', () => {
  expect(nearestIndex([null, 1, 3, 9], 2)).toBe(1);
  expect(nearestIndex([null, 1, 3, 9], 8)).toBe(3);
  expect(nearestIndex([null], 8)).toBeNull();
});
