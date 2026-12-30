import { expect, test } from 'vitest';
import { resample, resized } from './resample';

test('resampling by places, or evenly', () => {
  expect(resample([0, 10], 3)).toEqual([0, 5, 10]);
  expect(resample([0, 10, 20], 2)).toEqual([0, 20]);
  expect(resample([0, 10, 20], 3, [0, 1, 2], [0, 0.5, 4])).toEqual([0, 5, 20]);
  // If the places of only one of the two lists are known, both count as evenly spaced
  expect(resample([0, 10, 20], 5, [0, 1, 2])).toEqual([0, 5, 10, 15, 20]);
});

test('a value of a place that stays is kept to its last digit', () => {
  const values = [120, -400, 0.0001, 7.3];
  expect(resample(values, 5, [0, 1, 2, 3], [0, 1, 2, 3, 4])).toEqual([...values, 7.3]);
});

test('free elements at more places are those nearest', () => {
  const [a, b] = [{ value: 1 }, { value: 2, min: 0 }];
  expect(resized([a, b], 4)).toEqual([a, a, b, b]);
  expect(resized({ '*value': [1, 2], min: 0 }, 3)).toEqual({ '*value': [1, 1.5, 2], min: 0 });
  expect(resized({ '*value': [1, 2], min: 0 }, 1)).toEqual({ value: 1, min: 0 });
});
