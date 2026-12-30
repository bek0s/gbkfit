import { expect, test } from 'vitest';
import type { PVDiagram } from '@/entities/evaluation/views';
import { cropped, diagramRange, shapeOf, spanOf } from './diagrams';

// Two channels of five positions. The first and the last position are off the cube.
const PV: PVDiagram = {
  values: Float32Array.of(NaN, 1, 2, 3, NaN, NaN, NaN, 5, 6, NaN),
  positions: [-2, -1, 0, 1, 2],
  step: 1,
  spectral: [100, 110],
  unit: 'km/s',
};

test('a diagram has its channels as rows', () => {
  expect(shapeOf(PV)).toEqual([2, 5]);
});

test('a cut without a reach shows the positions with a value in some channel', () => {
  expect(spanOf(PV, null)).toEqual([1, 3]);
});

test('a cut with a reach shows the positions within it, also those without values', () => {
  expect(spanOf(PV, 2)).toEqual([0, 4]);
  expect(spanOf(PV, 1)).toEqual([1, 3]);
  expect(spanOf(PV, 0.4)).toEqual([2, 2]);
});

test('a cut off the cube shows no position', () => {
  expect(spanOf({ ...PV, values: new Float32Array(10).fill(NaN) }, null)).toBeNull();
});

test('a cropped diagram has the same values at the same positions', () => {
  const crop = cropped(PV, [1, 3]);
  expect([...crop.values]).toEqual([1, 2, 3, NaN, 5, 6]);
  expect(crop.positions).toEqual([-1, 0, 1]);
  expect(crop.spectral).toEqual(PV.spectral);
});

test('a diagram is cropped once, and stays itself if all of it is shown', () => {
  expect(cropped(PV, [1, 3])).toBe(cropped(PV, [1, 3]));
  expect(cropped(PV, [0, 4])).toBe(PV);
});

test('the colours start at the median, and do not follow blank pixels', () => {
  const values = Float32Array.from({ length: 1001 }, (_, i) => i);
  values[0] = NaN;
  expect(diagramRange({ ...PV, values })).toEqual([500, 999]);
  expect(diagramRange({ ...PV, values: Float32Array.of(3, 3, NaN) })).toEqual([3, 4]);
  expect(diagramRange({ ...PV, values: Float32Array.of(NaN) })).toEqual([0, 1]);
});
