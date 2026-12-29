import { expect, test } from 'vitest';
import { bandPath, linePath, stepPath } from './path';

const at = (value: number, i: number) => [10 * i, value] as const;

test('a line breaks where a value is not known', () => {
  expect(linePath([1, 2, null, 3, NaN], at)).toBe('M0.0,1.0L10.0,2.0M30.0,3.0');
  expect(linePath([null], at)).toBe('');
});

test('a step goes from one end of its bin to the other', () => {
  const ends = (value: number, i: number): [[number, number], [number, number]] => [
    [10 * i, value],
    [10 * i + 10, value],
  ];
  expect(stepPath([1, 2, null], ends)).toBe('M0.0,1.0L10.0,1.0L10.0,2.0L20.0,2.0');
});

test('a band closes over its two lines, and breaks where either is not known', () => {
  expect(bandPath([1, 1], [2, 3], at)).toBe('M0.0,2.0L10.0,3.0L10.0,1.0L0.0,1.0Z');
  expect(bandPath([1, 1, null, 1, 1, 1], [2, 3, 3, 4, 5, NaN], at)).toBe(
    'M0.0,2.0L10.0,3.0L10.0,1.0L0.0,1.0ZM30.0,4.0L40.0,5.0L40.0,1.0L30.0,1.0Z',
  );
  expect(bandPath([1, null, 1], [2, 2, 3], at)).toBe('');
});
