import { expect, test } from 'vitest';
import { roundBelow, roundNear, stepAbove, within } from './numbers';

test('a number is kept between two', () => {
  expect([-1, 3, 12].map((value) => within(value, 0, 10))).toEqual([0, 3, 10]);
});

test('a round number is 1, 2 or 5 times a power of 10', () => {
  expect([1, 1.9, 4.9, 50, 99].map(roundBelow)).toEqual([1, 1, 2, 50, 50]);
  // A number just below a round one because of rounding errors counts as the round one
  expect(roundBelow(0.1 * 3 - 0.1)).toBeCloseTo(0.2);
  expect([1.2, 3, 7, 8].map(roundNear)).toEqual([1, 2, 5, 10]);
  expect(roundNear(0.37)).toBeCloseTo(0.5);
  expect([1, 1.1, 2.1, 26, 51].map(stepAbove)).toEqual([1, 2, 2.5, 50, 100]);
});
