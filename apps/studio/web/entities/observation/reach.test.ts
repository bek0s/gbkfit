import { expect, test } from 'vitest';
import type { Sampling } from '@/shared/api/contract';
import { reachOf } from './reach';

const seen = (width: number, height: number, centre: [number, number]) =>
  ({ field: { width, height, centre } }) as Sampling;

test('the fields of observations reach as far as the largest of them, where it is', () => {
  expect(reachOf([seen(4, 6, [0, 0]), seen(2, 2, [0.5, -1])])).toBe(3);
  expect(reachOf([seen(4, 6, [0, 0]), seen(2, 2, [-10, 1])])).toBe(11);
  expect(reachOf([{ field: null } as Sampling])).toBeNull();
  expect(reachOf([])).toBeNull();
});
