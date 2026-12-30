// The mesh of a disk without thickness: a net of its rings and of angles around them
import type { SheetRing, Vector } from '@/shared/api/contract';

const ANGLES = 256;

/** The mesh of a sheet. The places and the areas are described in SHEET_VERTEX. */
export interface SheetMesh {
  /** The positions in space, in arcsec from the centre of the galaxy. */
  position: Float32Array;
  flatPlace: Float32Array;
  area: Float32Array;
  /** The corners of the triangles. */
  index: Uint32Array;
}

export function sheetMesh(rings: SheetRing[]): SheetMesh {
  const n = rings.length * ANGLES;
  const position = new Float32Array(3 * n);
  const flatPlace = new Float32Array(2 * n);
  const area = new Float32Array(3 * n);
  const index: number[] = [];
  rings.forEach(({ radius, centre, x_axis, y_axis }, k) => {
    // How the rings change with the radius
    const before = rings[Math.max(k - 1, 0)];
    const after = rings[Math.min(k + 1, rings.length - 1)];
    const change = (of: 'centre' | 'x_axis' | 'y_axis') =>
      sum([1, after[of]], [-1, before[of]]).map((d) => d / (after.radius - before.radius));
    const moves = { centre: change('centre'), x: change('x_axis'), y: change('y_axis') };
    for (let j = 0; j < ANGLES; j++) {
      const i = k * ANGLES + j;
      const angle = (2 * Math.PI * j) / ANGLES;
      const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
      const [x, y] = [radius * cos, radius * sin];
      position.set(sum([1, centre], [x, x_axis], [y, y_axis]), 3 * i);
      flatPlace.set([x, y], 2 * i);
      // One arcsec outwards in the image, and one along the ring, cover these lengths in space
      const outwards = sum(
        [cos, x_axis],
        [sin, y_axis],
        [1, moves.centre],
        [x, moves.x],
        [y, moves.y],
      );
      const along = sum([-sin, x_axis], [cos, y_axis]);
      area.set(cross(outwards, along), 3 * i);
      if (k === 0) continue;
      const next = k * ANGLES + ((j + 1) % ANGLES);
      index.push(i - ANGLES, i, next, i - ANGLES, next, next - ANGLES);
    }
  });
  return { position, flatPlace, area, index: Uint32Array.from(index) };
}

// The sum of vectors, each times a number
const sum = (...terms: [number, number[]][]): Vector =>
  [0, 1, 2].map((i) => terms.reduce((total, [by, v]) => total + by * v[i], 0)) as Vector;

const cross = ([a, b, c]: Vector, [d, e, f]: Vector): Vector => [
  b * f - c * e,
  c * d - a * f,
  a * e - b * d,
];
