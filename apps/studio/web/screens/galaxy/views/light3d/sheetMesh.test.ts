import { expect, test } from 'vitest';
import type { SheetRing, Vector } from '@/shared/api/contract';
import { sheetMesh } from './sheetMesh';

// A ring that is tilted about the axis x, by an angle in degrees
const ring = (radius: number, tilt: number, centre: Vector = [0, 0, 0]): SheetRing => {
  const angle = (tilt * Math.PI) / 180;
  return { radius, centre, x_axis: [1, 0, 0], y_axis: [0, Math.cos(angle), Math.sin(angle)] };
};

// The area of the triangles as they are seen along z, and the sum of the areas in the image times
// the part of them that is seen
function areas(rings: SheetRing[]) {
  const { position, flatPlace, area, index } = sheetMesh(rings);
  let [seen, told] = [0, 0];
  for (let t = 0; t < index.length; t += 3) {
    const corners = [...index.subarray(t, t + 3)];
    const size = (values: Float32Array, n: number) => {
      const [a, b, c] = corners.map((i) => [values[n * i], values[n * i + 1]]);
      return ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2;
    };
    const facing = corners.reduce((sum, i) => sum + area[3 * i + 2] / 3, 0);
    seen += size(position, 3);
    told += size(flatPlace, 2) * facing;
  }
  return { seen, told };
}

test('a flat sheet lies where its rings are, and says how much of it is seen', () => {
  const { position, area } = sheetMesh([ring(0, 60, [1, 2, 3]), ring(2, 60, [1, 2, 3])]);
  // The last ring begins on the axis x. A quarter of a turn on, it is on the axis y.
  const n = position.length / 6;
  expect([...position.subarray(3 * n, 3 * n + 3)]).toEqual([3, 2, 3]);
  const quarter = 3 * (n + n / 4);
  [1, 3, 3 + Math.sqrt(3)].forEach((at, i) => expect(position[quarter + i]).toBeCloseTo(at));
  for (let i = 2; i < area.length; i += 3) expect(area[i]).toBeCloseTo(0.5);
});

test('the pieces of a warped sheet cover the area that they say', () => {
  const rings = Array.from({ length: 41 }, (_, k) => ring(k / 4, 20 + k, [0.02 * k, 0, 0]));
  const { seen, told } = areas(rings);
  expect(seen).toBeGreaterThan(50);
  expect(told / seen).toBeCloseTo(1, 2);
});
