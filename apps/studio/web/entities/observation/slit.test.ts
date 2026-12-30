import { expect, test } from 'vitest';
import type { Slit } from '@/shared/api/contract';
import { slitOutline, slitSpectra } from './slit';

const slit = (more: Partial<Slit>) =>
  ({ centre: [0, 0], length: 8, width: 2, position_angle: 0, ...more }) as Slit;
const spectra = { values: new Float32Array(8), velocities: [0, 10], unit: 'Jy' };

test('the positions along a slit are the middles of equal steps about its centre', () => {
  expect(slitSpectra(spectra, slit({}))?.positions).toEqual([-3, -1, 1, 3]);
  expect(slitSpectra(undefined, slit({}))).toBeUndefined();
});

test('they are measured from the reference pixel, along the way of its position angle', () => {
  const north = slitSpectra(spectra, slit({ centre: [5, 10] }))!;
  expect(north.positions).toEqual([7, 9, 11, 13]);
  // At 90 degrees the positions increase to the east, where x decreases
  const east = slitSpectra(spectra, slit({ centre: [5, 10], position_angle: 90 }))!;
  expect(east.positions[0]).toBeCloseTo(-8);
  expect(east.positions[3]).toBeCloseTo(-2);
});

test('the outline of a slit is as long and as wide as it, about its centre', () => {
  const corners = slitOutline(slit({ centre: [5, 10] }))
    .slice(1, -1)
    .split('L')
    .map((corner) => corner.split(' ').map(Number));
  expect(corners.map(([x]) => Math.abs(x))).toEqual([1, 1, 1, 1]);
  expect(corners.map(([, y]) => Math.abs(y))).toEqual([4, 4, 4, 4]);
  expect(new Set(corners.map(String)).size).toBe(4);
});
