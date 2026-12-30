import { expect, test } from 'vitest';
import { momentsOfRegions, noiseOfRegions, onPixels, outlineOf } from './regions';

test('the moments of the spectra of regions, of the channels above a floor', () => {
  // Two regions with three channels of 10 km/s. The second region has no light.
  const spectra = new Float32Array([1, 0, 2, 0, 1, 0]);
  const { intensity, velocity, dispersion } = momentsOfRegions(spectra, [90, 100, 110], null);
  expect([...intensity]).toEqual([40, 0]);
  expect(velocity[0]).toBe(100);
  expect(dispersion[0]).toBeCloseTo(Math.sqrt(50));
  expect(velocity[1]).toBeNaN();
  expect(momentsOfRegions(spectra, [90, 100, 110], new Float32Array([1.5, 1])).dispersion[0]).toBe(
    0,
  );
});

test('the noise of each region is about its own spectrum', () => {
  expect([
    ...noiseOfRegions(new Float32Array([3, 1, 1, 1]), new Float32Array([1, 1, 3, 1]), 2),
  ]).toEqual([2, 0]);
});

test('regions on their pixels, and the lines about them', () => {
  const region = [0, 0, -1, 1];
  expect([...onPixels(new Float32Array([5, 6]), region)]).toEqual([5, 5, NaN, 6]);
  const count = (one: number | null) =>
    outlineOf(region, 2, one, (corner) => corner).split('M').length - 1;
  // The region of two pixels has six sides, the region of one pixel has four, and they share one
  // side. Each side is drawn as two halves.
  expect([count(0), count(1), count(null)]).toEqual([12, 8, 18]);
  // The outline of a round region of one pixel goes from the middle of each side to the middle of
  // the next
  expect(outlineOf([0], 1, 0, (corner) => corner, true)).toBe(
    'M0.5 0L0 0.5M0.5 0L1 0.5M0.5 1L0 0.5M0.5 1L1 0.5',
  );
});
