import { expect, test } from 'vitest';
import { scaleOf, type Curve } from './curves';

const curve = (values: (number | null)[], band?: Curve['band']): Curve => ({
  name: 'v',
  label: 'v',
  colour: 'cat1',
  values,
  band,
});

test('the scale of curves holds 0, their bands and a round number over them', () => {
  const { ticks, at } = scaleOf(
    [curve([null, 50, 90], { low: [40, 80], high: [60, 100] })],
    false,
  )!;
  expect(ticks).toEqual([0, 50, 100]);
  expect(at(0)).toBe(0);
  expect(at(100)! < 1).toBe(true);
  expect(at(null)).toBeNull();
});

test('curves of nothing but 0 have no scale', () => {
  expect(scaleOf([], false)).toBeNull();
  expect(scaleOf([curve([0, null, 0])], false)).toBeNull();
  expect(scaleOf([curve([0, -1])], true)).toBeNull();
});

test('a logarithmic scale has the decades of the values above 0, not too many', () => {
  const { ticks, at } = scaleOf([curve([0, 2, 300])], true)!;
  expect(ticks).toEqual([1, 10, 100, 1000]);
  expect(at(10)).toBeCloseTo(1 / 3);
  expect(at(0)).toBeNull();
  const deep = scaleOf([curve([1e-9, 1])], true)!;
  expect(deep.ticks[0]).toBeCloseTo(1e-5);
  expect(deep.at(1e-9)).toBe(0);
});

test('a logarithmic scale of one power of ten has the decade under it', () => {
  expect(scaleOf([curve([10])], true)!.ticks).toEqual([1, 10]);
});
