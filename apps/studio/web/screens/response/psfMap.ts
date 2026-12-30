// The map of a PSF: a square on the sky around the centre of the PSF, and what is drawn on it.
import type { PsfDrawing } from '@/entities/response/queries';
import { contourPath } from '@/shared/lib/contour';
import type { Pixel, Region } from '@/shared/map/pixels';
import { ticks } from '@/shared/plot/ticks';
import { SCALES, scaled, type ResponseScale } from './scale';

export interface PsfMap {
  // The values of the server as ny rows of nx pixels, from the bottom, and the same values on the
  // scale that is shown
  rows: number[][];
  values: Float32Array;
  shape: [ny: number, nx: number];
  peak: number;
  centre: Pixel;
  // The size of a pixel along x and along y (arcsec)
  step: [number, number];
  shown: Region;
  // The path of the contour at half the peak; empty if there is none
  half: string;
}

export function psfMapOf(
  { values, shape, pixel_scale: step }: Pick<PsfDrawing, 'values' | 'shape' | 'pixel_scale'>,
  scale: ResponseScale,
): PsfMap {
  const [ny, nx] = shape;
  const flat = Array.from(values);
  const rows = Array.from({ length: ny }, (_, y) => flat.slice(y * nx, (y + 1) * nx));
  // Math.max(...flat) would overflow the stack for a large map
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

// The region that is shown. It reaches as far from the centre as the farthest pixel above the
// floor, e.g. the tips of a thin, tilted PSF. The region is a square on the sky, so that it can
// have different numbers of pixels along x and along y.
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

// The text for the offset of a pixel from the centre along an axis (arcsec). It has one digit more
// than the size of the pixels needs.
export function pixelOffsetText(pixel: number, centre: number, step: number): string {
  const offset = (pixel - centre) * step;
  const sign = offset > 0 ? '+' : offset < 0 ? '−' : '';
  const decimals = Math.max(0, 1 - Math.floor(Math.log10(Math.abs(step)) + 1e-9));
  return `${sign}${Math.abs(offset).toFixed(decimals)}″`;
}

// Round offsets from the centre along a side of the map, which goes from the pixel `first` to the
// pixel `last` and is `length` px long. `at` is the place of an offset as a fraction of the length.
// There is no offset at the end of the side, because the numbers of the cut beside it start there.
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
