// The geometry of a cut across a map: a line between two of its pixels.
import { directionOf, skyAlong, type SkyFrame } from '@/shared/lib/sky';

// A pixel of a map (x, y; y up), or a place between pixels
export type Pixel = [x: number, y: number];

// A cut: its two ends
export type Line = [from: Pixel, to: Pixel];

export function middleOf([[x0, y0], [x1, y1]]: Line): Pixel {
  return [(x0 + x1) / 2, (y0 + y1) / 2];
}

// The position angle on the sky of the direction from one end to the other
// (degrees, from north to east: 0 to 360); without a frame, on the pixels
// (from +y towards -x, as the server cuts a cube along it)
export function angleOf([[x0, y0], [x1, y1]]: Line, frame: SkyFrame | null): number {
  const [sx, sy] = frame?.step ?? [1, 1];
  const angle = (Math.atan2(-(x1 - x0) * sx, (y1 - y0) * sy) * 180) / Math.PI + (frame?.rota ?? 0);
  return ((angle % 360) + 360) % 360;
}

// The cut across a map of a shape (nx, ny) and a frame at a position angle,
// its ends as far on the sky (a half of its length, in the units of
// skyAlong) from a pixel, but on the map
function cutAt(
  [nx, ny]: number[],
  frame: SkyFrame | null,
  centre: Pixel,
  pa: number,
  half: number,
): Line {
  const [dx, dy] = directionOf(pa, frame);
  const pixels = half / skyAlong([dx, dy], frame);
  // How far the map goes from the pixel along an axis
  const room = (side: 1 | -1, direction: number, from: number, size: number) =>
    Math.abs(direction) < 1e-9
      ? Infinity
      : ((side * direction > 0 ? size - 1 : 0) - from) / (side * direction);
  const end = (side: 1 | -1): Pixel => {
    const reach = Math.min(pixels, room(side, dx, centre[0], nx), room(side, dy, centre[1], ny));
    return [centre[0] + side * reach * dx, centre[1] + side * reach * dy];
  };
  return [end(-1), end(1)];
}

// The cut across a map through a pixel (or the middle of the map, if it is
// off it) at a position angle, its ends a fraction of the map from it, or
// without an angle, across the middle of the map
export function cutThrough(
  [nx, ny]: number[],
  frame: SkyFrame | null,
  pixel: Pixel | null,
  pa: number | null,
  fraction: number,
): Line {
  const middle: Pixel = [(nx - 1) / 2, (ny - 1) / 2];
  const centre =
    pixel && pixel[0] >= 0 && pixel[1] >= 0 && pixel[0] <= nx - 1 && pixel[1] <= ny - 1
      ? pixel
      : middle;
  if (pa === null) {
    const y = Math.round((ny - 1) / 2);
    return [
      [Math.round(nx * (0.5 - fraction)), y],
      [Math.round(nx * (0.5 + fraction) - 1), y],
    ];
  }
  const size = Math.min(nx * skyAlong([1, 0], frame), ny * skyAlong([0, 1], frame));
  return cutAt([nx, ny], frame, centre, pa, size * fraction);
}

// A cut turned about its middle to a position angle, as long on the sky
export function turned(shape: number[], frame: SkyFrame | null, line: Line, pa: number): Line {
  const [[x0, y0], [x1, y1]] = line;
  return cutAt(shape, frame, middleOf(line), pa, skyAlong([x1 - x0, y1 - y0], frame) / 2);
}

// The pixels of a map of a shape (nx, ny) along a cut, the nearest of
// every step of a pixel along it from its first end, each with its
// distance from the middle of the cut (pixels)
export function alongCut(
  [nx, ny]: number[],
  [[x0, y0], [x1, y1]]: Line,
): { t: number; x: number; y: number }[] {
  const length = Math.hypot(x1 - x0, y1 - y0);
  const steps = Math.max(1, Math.round(length));
  return Array.from({ length: steps + 1 }, (_, k) => k / steps)
    .map((f) => ({
      t: (f - 0.5) * length,
      x: Math.round(x0 + f * (x1 - x0)),
      y: Math.round(y0 + f * (y1 - y0)),
    }))
    .filter(({ x, y }) => x >= 0 && y >= 0 && x < nx && y < ny);
}
