// The geometry of a cut across a map: a line between two of its pixels.
import { directionOf, skyAlong, type SkyFrame } from '@/shared/lib/sky';
import type { Pixel } from './pixels';

// The two ends of a cut
export type CutLine = [from: Pixel, to: Pixel];

export function middleOf([[x0, y0], [x1, y1]]: CutLine): Pixel {
  return [(x0 + x1) / 2, (y0 + y1) / 2];
}

// The position angle of a cut on the sky, from its first end to its last (degrees from north to
// east, 0 to 360). Without a frame the angle is the one in the pixels, from +y towards -x. The
// server uses the angle in the pixels when it cuts a cube.
export function angleOf([[x0, y0], [x1, y1]]: CutLine, frame: SkyFrame | null): number {
  const [sx, sy] = frame?.step ?? [1, 1];
  const angle = (Math.atan2(-(x1 - x0) * sx, (y1 - y0) * sy) * 180) / Math.PI + (frame?.rota ?? 0);
  return ((angle % 360) + 360) % 360;
}

// The cut through `centre` at a position angle. The two ends are `half` away from the centre on the
// sky, in the units of skyAlong. An end that would fall outside the map is moved to the edge of the
// map.
function cutAt(
  [nx, ny]: number[],
  frame: SkyFrame | null,
  centre: Pixel,
  pa: number,
  half: number,
): CutLine {
  const [dx, dy] = directionOf(pa, frame);
  const pixels = half / skyAlong([dx, dy], frame);
  // The distance from the centre to the edge of the map, along one axis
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

// The first cut that a viewer offers. The cut goes through `pixel` at a position angle, and each
// half is as long as a fraction of the map. If the pixel is outside the map, the cut goes through
// the middle of the map. If the angle is not known, the cut goes across the middle of the map, from
// left to right.
export function cutThrough(
  [nx, ny]: number[],
  frame: SkyFrame | null,
  pixel: Pixel | null,
  pa: number | null,
  fraction: number,
): CutLine {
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

// A cut that is turned about its middle to another position angle and keeps its length on the sky
export function turned(
  shape: number[],
  frame: SkyFrame | null,
  line: CutLine,
  pa: number,
): CutLine {
  const [[x0, y0], [x1, y1]] = line;
  return cutAt(shape, frame, middleOf(line), pa, skyAlong([x1 - x0, y1 - y0], frame) / 2);
}

// The pixels along a cut, from its first end, in steps of about one pixel. `t` is the distance of a
// pixel from the middle of the cut, in pixels. Pixels outside the map are left out.
export function alongCut(
  [nx, ny]: number[],
  [[x0, y0], [x1, y1]]: CutLine,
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
