// The pixels of a map on the sky, as the model measures positions there
// (arcsec, from a reference pixel, as xpos and ypos): their size, that
// pixel (x, y; 0-based), and their rotation, the position angle of their
// y axis (degrees, from +y towards -x).

import type { SkyFrame as SkyPixels } from '@/shared/api/contract';
import { readable, significant } from './format';

export interface SkyFrame {
  step: [number, number];
  rpix: [number, number];
  rota: number;
}

// The ellipse of a PSF or a beam at half its maximum: its FWHM along its axes (arcsec), and
// the position angle of the major one (degrees, from north to east)
export interface Ellipse {
  major: number;
  minor: number;
  angle: number;
}

// The beam of the data, the PSF of a radio map
export interface Beam extends Ellipse {
  // What it is called, if not a beam
  name?: string;
}

// That of the pixels of an observation, as the server gives it (null: it has
// none)
export function skyFrameOf(sky: SkyPixels | null): SkyFrame | null {
  return sky && { step: sky.pixel_scale, rpix: sky.reference_pixel, rota: sky.rotation };
}

// The frame of an array of the server (its step, reference pixel and
// rotation), if it has coordinates on the sky
export function frameOf(
  step: number[] | null | undefined,
  rpix: number[] | null | undefined,
  rota = 0,
): SkyFrame | null {
  if (!step || !rpix || step.length < 2 || rpix.length < 2 || !step[0] || !step[1]) return null;
  return { step: [step[0], step[1]], rpix: [rpix[0], rpix[1]], rota };
}

// A vector on the sky, along the axes of pixels of a rotation (degrees)
function turned([x, y]: [number, number], rota: number): [number, number] {
  const angle = (rota * Math.PI) / 180;
  const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
  return [cos * x + sin * y, cos * y - sin * x];
}

// The pixel of a frame at a position on the sky (as the library's
// sky_to_pixel)
export function pixelOf(
  position: [number, number],
  { step, rpix, rota }: SkyFrame,
): [number, number] {
  const [x, y] = turned(position, rota);
  return [rpix[0] + x / step[0], rpix[1] + y / step[1]];
}

// The position on the sky of a pixel of a frame
export function skyOf([x, y]: [number, number], { step, rpix, rota }: SkyFrame): [number, number] {
  return turned([(x - rpix[0]) * step[0], (y - rpix[1]) * step[1]], -rota);
}

// The height of the pixels of a frame over their width, on the sky (1 if
// not known)
export function pixelRatio(frame: SkyFrame | null): number {
  return frame ? Math.abs(frame.step[1] / frame.step[0]) : 1;
}

// The direction on the pixels of a frame of a position angle on the sky
// (degrees, from +y towards -x), of a length of 1 pixel: that of the angle
// itself, if they are square and not turned, or not known
export function directionOf(pa: number, frame: SkyFrame | null): [number, number] {
  const angle = ((pa - (frame?.rota ?? 0)) * Math.PI) / 180;
  const [sx, sy] = frame?.step ?? [1, 1];
  const [dx, dy] = [-Math.sin(angle) / sx, Math.cos(angle) / sy];
  const length = Math.hypot(dx, dy);
  return [dx / length, dy / length];
}

// How much sky a step of 1 pixel along a direction on the pixels of a
// frame spans (arcsec; 1 pixel, if not known)
export function skyAlong([dx, dy]: [number, number], frame: SkyFrame | null): number {
  const [sx, sy] = frame?.step ?? [1, 1];
  return Math.hypot(dx * sx, dy * sy);
}

// A field on the sky: its centre, and its size along its pixels (x, y;
// arcsec)
interface SkyField {
  centre: [number, number];
  size: [number, number];
}

// The frame of a map of nx by ny pixels of a step about a centre (e.g. a
// render of a galaxy, about it)
export function frameAbout(
  centre: [number, number],
  step: number,
  [nx, ny]: [number, number],
): SkyFrame {
  return {
    step: [step, step],
    rpix: [(nx - 1) / 2 - centre[0] / step, (ny - 1) / 2 - centre[1] / step],
    rota: 0,
  };
}

// The field of a map of nx by ny pixels of a frame
export function fieldOf(frame: SkyFrame, [nx, ny]: [number, number]): SkyField {
  return {
    centre: skyOf([(nx - 1) / 2, (ny - 1) / 2], frame),
    size: [nx * Math.abs(frame.step[0]), ny * Math.abs(frame.step[1])],
  };
}

// Whether two fields have some sky in common
export function overlap(a: SkyField, b: SkyField): boolean {
  return [0, 1].every((i) => Math.abs(a.centre[i] - b.centre[i]) < (a.size[i] + b.size[i]) / 2);
}

// ---------------------------------------------------------------------------
// In words

// An offset on the sky, arcsec to the west and to the north, to as many digits,
// or to whole arcseconds if it has more
export function offsetText(offset: [number, number], digits = 3): string {
  const text = (x: number) => {
    const whole = Math.trunc(Math.abs(x)).toString().length;
    // What is left of the arithmetic of a 0 is 0
    return readable(Math.abs(x) < 1e-9 ? 0 : x, Math.max(digits, whole));
  };
  return `(${offset.map((x) => `${text(x)}″`).join(', ')})`;
}

// A pixel, from the reference pixel
export function skyText(pixel: [number, number], frame: SkyFrame): string {
  return offsetText(skyOf(pixel, frame));
}

// A length in space, in kpc, or, of less than a tenth of one, in pc
export function lengthText(kpc: number, digits = 2): string {
  return kpc < 0.1 ? `${significant(kpc * 1000, digits)} pc` : `${significant(kpc, digits)} kpc`;
}

// ---------------------------------------------------------------------------
// Fields

// The round fields that a zoom steps through (their width, arcsec, times a power
// of ten): those the server fits the field to (see its lenses)
const ROUND_FIELDS = [1, 1.5, 2, 3, 4, 6, 8];

// The round field next to a field, wider or narrower
export function nextField(field: number, wider: boolean): number {
  const power = 10 ** Math.floor(Math.log10(field));
  const rounds = [power / 10, power, power * 10].flatMap((p) =>
    ROUND_FIELDS.map((r) => Number((r * p).toPrecision(2))),
  );
  const near = field * 1e-9;
  return wider
    ? rounds.find((r) => r > field + near)!
    : rounds.reverse().find((r) => r < field - near)!;
}
