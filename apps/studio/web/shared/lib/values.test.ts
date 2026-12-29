import { expect, test } from 'vitest';
import { settled, snap } from './values';

test('a value is wrapped into its period without the noise of the arithmetic', () => {
  const angle = { period: 180 };
  expect(settled(294.1, angle)).toBe(114.1);
  expect(settled(-65.9, angle)).toBe(114.1);
  expect(settled(180, angle)).toBe(0);
  expect(settled(-1e-14, angle)).toBe(0);
  // One in its period is kept as typed
  expect(settled(114.10000000000002, angle)).toBe(114.10000000000002);
});

test('a value is kept in its valid range, off an end that it leaves out', () => {
  const ratio = {
    valid_range: { min: 0, max: 1, is_min_exclusive: true, is_max_exclusive: false },
  };
  expect(settled(7, ratio)).toBe(1);
  expect(settled(-1, ratio)).toBeNull();
});

test('a value dragged is rounded to a thousandth of its span', () => {
  expect(snap(114.0963, [0, 180])).toBe(114.1);
  expect(snap(1.23456, [0, 4])).toBe(1.235);
});
