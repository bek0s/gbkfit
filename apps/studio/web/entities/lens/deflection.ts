// The images of a source behind a lens. The server gives the deflection of the lens on a grid over
// a field. Each point of the image plane is traced back to the source plane: beta = theta - alpha.
import type { LensDrawing } from './queries';

// A round Gaussian test source: its centre and its dispersion (arcsec)
export interface Source {
  x: number;
  y: number;
  size: number;
}

type AtPoint<T> = (x: number, y: number) => T;

// The light of a source at a point of the source plane; 1 at its centre
export const lightOf = (source: Source, x: number, y: number): number =>
  Math.exp(-((x - source.x) ** 2 + (y - source.y) ** 2) / (2 * source.size ** 2));

// The function that gives, for a point of the image plane, the point of the source plane that its
// light comes from
export function raysOf(view: LensDrawing): AtPoint<[x: number, y: number]> {
  const at = gridOf(view);
  return (x, y) => {
    const place = at(x, y);
    return [
      x - bilinear(view.alphaX, view.size, place),
      y - bilinear(view.alphaY, view.size, place),
    ];
  };
}

// The convergence and the magnification of the lens at a point, from finite differences on the
// grid. The convergence is half the divergence of the deflection. The magnification is one over the
// determinant of the Jacobian of the mapping, and keeps its sign.
export function fieldsOf(view: LensDrawing): { kappa: AtPoint<number>; mu: AtPoint<number> } {
  const { size, half_width: half, alphaX: ax, alphaY: ay } = view;
  const step = (2 * half) / (size - 1);
  const slope = (values: ArrayLike<number>, i: number, j: number, along: 'x' | 'y') => {
    const [place, stride] = along === 'x' ? [i, 1] : [j, size];
    const [before, after] = [Math.max(0, place - 1), Math.min(size - 1, place + 1)];
    const at = (k: number) => values[j * size + i + (k - place) * stride];
    return (at(after) - at(before)) / ((after - before) * step);
  };
  const kappa = new Float64Array(size * size);
  const det = new Float64Array(size * size);
  for (let j = 0; j < size; j++) {
    for (let i = 0; i < size; i++) {
      const [xx, xy] = [slope(ax, i, j, 'x'), slope(ax, i, j, 'y')];
      const [yx, yy] = [slope(ay, i, j, 'x'), slope(ay, i, j, 'y')];
      kappa[j * size + i] = 0.5 * (xx + yy);
      det[j * size + i] = (1 - xx) * (1 - yy) - xy * yx;
    }
  }
  const at = gridOf(view);
  return {
    kappa: (x, y) => bilinear(kappa, size, at(x, y)),
    mu: (x, y) => 1 / bilinear(det, size, at(x, y)),
  };
}

// The least and the most points across the field that are used to sum the light of a source
const POINTS = [300, 900];

// How many times the lens magnifies a source: the light of all its images in the field over the
// light of the source. The points are close enough together for the size of the source.
export function magnificationOf(view: LensDrawing, source: Source): number {
  const { half_width: half, centre } = view;
  const n = Math.min(POINTS[1], Math.max(POINTS[0], Math.ceil((6 * half) / source.size)));
  const step = (2 * half) / n;
  const [x0, y0] = [centre[0] - half + step / 2, centre[1] - half + step / 2];
  const rays = raysOf(view);
  let sum = 0;
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++) sum += lightOf(source, ...rays(x0 + i * step, y0 + j * step));
  return (sum * step ** 2) / (2 * Math.PI * source.size ** 2);
}

// The function that turns a point (arcsec) into a place on the grid, in steps of the grid
function gridOf({
  half_width: half,
  centre: [cx, cy],
  size,
}: LensDrawing): AtPoint<[x: number, y: number]> {
  const perArcsec = (size - 1) / (2 * half);
  return (x, y) => [(x - cx + half) * perArcsec, (y - cy + half) * perArcsec];
}

// A value between the points of a grid, by bilinear interpolation. The grid has n rows of n values,
// the first row at the lowest y.
function bilinear(values: ArrayLike<number>, n: number, [x, y]: [number, number]): number {
  const x0 = Math.max(0, Math.min(n - 2, Math.floor(x)));
  const y0 = Math.max(0, Math.min(n - 2, Math.floor(y)));
  const fx = Math.min(1, Math.max(0, x - x0));
  const fy = Math.min(1, Math.max(0, y - y0));
  const at = (i: number, j: number) => values[j * n + i];
  return (
    (at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx) * (1 - fy) +
    (at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx) * fy
  );
}
