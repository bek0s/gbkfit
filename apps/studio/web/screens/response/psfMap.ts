// The map of a PSF as it is shown: a square of the sky about its centre, and what
// is drawn on it.
import type { PsfDrawing } from '@/entities/response/queries';
import { contourPath } from '@/shared/lib/contour';
import type { Region } from '@/shared/map/pixels';
import { ticks } from '@/shared/plot/ticks';
import { SCALES, scaled, type Scale } from './scale';

export type Pixel = [x: number, y: number];

export interface PsfMap {
  // ny rows of nx, from the bottom: as drawn, and on the scale
  rows: number[][];
  values: Float32Array;
  shape: [ny: number, nx: number];
  peak: number;
  centre: Pixel;
  // The size of a pixel along x and along y, arcsec
  step: [number, number];
  shown: Region;
  // The path of the contour at half its peak, empty if it has none
  half: string;
}

export function psfMapOf(
  { values, shape, pixel_scale: step }: Pick<PsfDrawing, 'values' | 'shape' | 'pixel_scale'>,
  scale: Scale,
): PsfMap {
  const [ny, nx] = shape;
  const flat = Array.from(values);
  const rows = Array.from({ length: ny }, (_, y) => flat.slice(y * nx, (y + 1) * nx));
  // Not Math.max(...flat), which overflows the stack on a large map
  const peak = flat.reduce((a, b) => Math.max(a, b), -Infinity);
  const centre: Pixel = [Math.floor(nx / 2), Math.floor(ny / 2)];
  return {
    rows,
    values: Float32Array.from(scaled(flat, peak, scale)),
    shape,
    peak,
    centre,
    step,
    shown: regionOf(rows, centre, step, peak * SCALES[scale].faintest),
    half: contourPath(rows, peak / 2),
  };
}

// The pixels out to the farthest from the centre, in any direction, that is above
// a floor, e.g. the tips of a thin PSF, tilted: a square on the sky, of as many
// pixels along x and along y as their sizes make it
function regionOf(
  rows: number[][],
  [cx, cy]: Pixel,
  step: [number, number],
  floor: number,
): Region {
  const [dx, dy] = step.map(Math.abs);
  let reach = Math.max(dx, dy);
  rows.forEach((row, j) =>
    row.forEach((value, i) => {
      if (value > floor) reach = Math.max(reach, Math.abs(i - cx) * dx, Math.abs(j - cy) * dy);
    }),
  );
  const [hx, hy] = [Math.ceil(reach / dx) + 1, Math.ceil(reach / dy) + 1];
  const [ny, nx] = [rows.length, rows[0]?.length ?? 0];
  return [
    Math.max(0, cx - hx),
    Math.min(nx - 1, cx + hx),
    Math.max(0, cy - hy),
    Math.min(ny - 1, cy + hy),
  ];
}

// The offset of a pixel from the centre along an axis in words, arcsec, to a
// digit below the size of the pixels
export function offsetText(pixel: number, centre: number, step: number): string {
  const offset = (pixel - centre) * step;
  const sign = offset > 0 ? '+' : offset < 0 ? '−' : '';
  const decimals = Math.max(0, 1 - Math.floor(Math.log10(Math.abs(step)) + 1e-9));
  return `${sign}${Math.abs(offset).toFixed(decimals)}″`;
}

// Round offsets from the centre along a side of the map, from its first pixel to
// its last, each at its place, a fraction of its length (px); none at its end,
// where the numbers of the cut beside it begin
export function offsetTicks(
  [first, last]: [number, number],
  centre: number,
  step: number,
  length: number,
): { offset: number; at: number }[] {
  const count = Math.max(2, Math.floor(length / 55));
  return ticks((first - 0.5 - centre) * step, (last + 0.5 - centre) * step, count)
    .map((offset) => ({ offset, at: (offset / step + centre + 0.5 - first) / (last - first + 1) }))
    .filter(({ at }) => (1 - at) * length > 12);
}
