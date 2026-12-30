import { expect, test } from 'vitest';
import type { GalaxyVolume } from '@/entities/galaxy/queries';
import { slicesOf } from './slices';

// A galaxy with slices of 1 by 2 voxels, 3 arcsec apart. `lights` has the light of each slice.
const volumeOf = (plane: number, lights: number[]): GalaxyVolume => ({
  dtype: '<f4',
  arrays: [],
  pixel_scale: 1,
  depth_scale: 3,
  plane,
  shape: [lights.length, 1, 2],
  values: Float32Array.from(lights.flatMap((light) => [light, 0])),
});

const heightsAndLights = (volume: GalaxyVolume) =>
  slicesOf(volume).map(({ height, values }) => [height, values[0]]);

test('the slices are the plane and the first above it with half and a tenth of its light', () => {
  expect(heightsAndLights(volumeOf(1, [6, 10, 6, 5, 4, 1, 0]))).toEqual([
    [0, 10],
    [6, 5],
    [12, 1],
  ]);
});

test('of light that does not fall so far, the last slice stands for them, once', () => {
  expect(heightsAndLights(volumeOf(0, [10, 9, 8]))).toEqual([
    [0, 10],
    [6, 8],
  ]);
  expect(heightsAndLights(volumeOf(0, [10]))).toEqual([[0, 10]]);
});

test('a plane between two slices is that nearest, in the volume', () => {
  expect(heightsAndLights(volumeOf(0.6, [1, 10, 0]))[0]).toEqual([0, 10]);
  expect(heightsAndLights(volumeOf(7, [1, 10]))).toEqual([[0, 10]]);
});
