import { expect, test } from 'vitest';
import { curvesTable, scaleOf, type Curve } from './curves';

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

test('curves have the ends of their bands, and radii of their own', () => {
  const rotation = {
    name: 'rotation',
    label: '',
    colour: '',
    values: [50, null],
    band: { low: [40, null], high: [60, null] },
  };
  const inner = { name: 'inner', label: '', colour: '', values: [7], radius: [0.5] };
  expect(curvesTable([{ curves: [rotation, inner], unit: 'km/s' }], [1, 2])).toEqual([
    [
      'radius (arcsec)',
      'rotation (km/s)',
      'rotation low (km/s)',
      'rotation high (km/s)',
      'inner radius (arcsec)',
      'inner (km/s)',
    ],
    [1, 50, 40, 60, 0.5, 7],
    [2, null, null, null, null, null],
  ]);
  expect(curvesTable([{ curves: [inner], unit: '' }], [0.5])).toEqual([
    ['radius (arcsec)', 'inner'],
    [0.5, 7],
  ]);
});
