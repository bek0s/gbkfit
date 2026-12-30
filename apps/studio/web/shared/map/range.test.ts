import { expect, test } from 'vitest';
import { robustRange, velocityRange } from './range';

const values = Float32Array.from([50, 60, 70, 140, NaN]);

test('the colours of a map diverge about their middle', () => {
  expect(robustRange(values, 'sequential')).toEqual([50, 140]);
  expect(robustRange(values, 'zero')).toEqual([-140, 140]);
  expect(robustRange(values, 'median')).toEqual([0, 140]);
  // All velocities are above the systemic velocity, but not far from it
  expect(robustRange(values, 5)).toEqual([-130, 140]);
  // All velocities are far from this one, so the colours diverge about their median
  expect(robustRange(values, 900)).toEqual([0, 140]);
});

test('velocities all but equal have one colour', () => {
  expect(velocityRange([15, 15.00001])[0]).toBeCloseTo(14);
  expect(velocityRange([15, 15])).toEqual([14, 16]);
  expect(velocityRange([10, 30])).toEqual([10, 30]);
});
