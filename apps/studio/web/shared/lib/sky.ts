// Positions on the sky, and the pixels of maps there. Positions are in arcsec from a reference
// pixel, as the parameters xpos and ypos of a model.

import type { SkyFrame as SkyPixels } from '@/shared/api/contract';
import { readable, significant } from './format';

// How the pixels of a map lie on the sky. `step` is the size of a pixel (arcsec), `rpix` the
// reference pixel (x, y; from 0), and `rota` the position angle of the y axis of the pixels
// (degrees, from +y towards -x).
export interface SkyFrame {
  step: [number, number];
  rpix: [number, number];
  rota: number;
}

// The ellipse of a PSF or a beam at half its maximum. `major` and `minor` are the FWHM along the
// two axes (arcsec). `angle` is the position angle of the major axis (degrees, from north to east).
export interface Ellipse {
  major: number;
  minor: number;
  angle: number;
}

// The beam that is drawn on a map. The beam is the PSF of a radio map.
export interface Beam extends Ellipse {
  // The word for the ellipse if "beam" is not right, e.g. PSF
  name?: string;
}

// The frame of the pixels of an observation, as the server sends it; null if the observation has no
// pixels on the sky
export function skyFrameOf(sky: SkyPixels | null): SkyFrame | null {
  return sky && { step: sky.pixel_scale, rpix: sky.reference_pixel, rota: sky.rotation };
}

// The frame of an array, from the step, the reference pixel and the rotation that the server sends;
// null if the array has no coordinates on the sky
export function frameOf(
  step: number[] | null | undefined,
  rpix: number[] | null | undefined,
  rota = 0,
): SkyFrame | null {
  if (!step || !rpix || step.length < 2 || rpix.length < 2 || !step[0] || !step[1]) return null;
  return { step: [step[0], step[1]], rpix: [rpix[0], rpix[1]], rota };
}

// The components of a vector on the sky along the axes of pixels that are rotated (degrees)
function turned([x, y]: [number, number], rota: number): [number, number] {
  const angle = (rota * Math.PI) / 180;
  const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
  return [cos * x + sin * y, cos * y - sin * x];
}

// The pixel at a position on the sky, as the library's sky_to_pixel computes it
export function pixelOf(
  position: [number, number],
  { step, rpix, rota }: SkyFrame,
): [number, number] {
  const [x, y] = turned(position, rota);
  return [rpix[0] + x / step[0], rpix[1] + y / step[1]];
}

// The position on the sky of a pixel
export function skyOf([x, y]: [number, number], { step, rpix, rota }: SkyFrame): [number, number] {
  return turned([(x - rpix[0]) * step[0], (y - rpix[1]) * step[1]], -rota);
}

// The height of a pixel over its width, both on the sky; 1 if the frame is not known
export function pixelRatio(frame: SkyFrame | null): number {
  return frame ? Math.abs(frame.step[1] / frame.step[0]) : 1;
}

// The direction of a position angle on the sky (degrees, from +y towards -x) as a step of length 1
// in the pixels of a frame. The direction in the pixels differs from the angle if the pixels are
// not square or are rotated. Without a frame the pixels are taken to be neither.
export function directionOf(pa: number, frame: SkyFrame | null): [number, number] {
  const angle = ((pa - (frame?.rota ?? 0)) * Math.PI) / 180;
  const [sx, sy] = frame?.step ?? [1, 1];
  const [dx, dy] = [-Math.sin(angle) / sx, Math.cos(angle) / sy];
  const length = Math.hypot(dx, dy);
  return [dx / length, dy / length];
}

// The length on the sky (arcsec) of a step in the pixels of a frame; the length in pixels if the
// frame is not known
export function skyAlong([dx, dy]: [number, number], frame: SkyFrame | null): number {
  const [sx, sy] = frame?.step ?? [1, 1];
  return Math.hypot(dx * sx, dy * sy);
}

// A rectangle on the sky, along the axes of its pixels (arcsec)
interface SkyField {
  centre: [number, number];
  size: [number, number];
}

// The frame of a map of nx by ny pixels with a given position at its middle, e.g. of a render of a
// galaxy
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

// The part of the sky that a map of nx by ny pixels covers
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

// The text of an offset on the sky: the arcsec to the west and to the north, to a number of digits.
// A number with more digits before the decimal point keeps them all.
export function offsetText(offset: [number, number], digits = 3): string {
  const text = (x: number) => {
    const whole = Math.trunc(Math.abs(x)).toString().length;
    // A tiny number is a rounding error in the place of 0
    return readable(Math.abs(x) < 1e-9 ? 0 : x, Math.max(digits, whole));
  };
  return `(${offset.map((x) => `${text(x)}″`).join(', ')})`;
}

// The text of the position of a pixel, as an offset from the reference pixel
export function skyText(pixel: [number, number], frame: SkyFrame): string {
  return offsetText(skyOf(pixel, frame));
}

// The text of a length in kpc, or in pc if the length is below 0.1 kpc
export function lengthText(kpc: number, digits = 2): string {
  return kpc < 0.1 ? `${significant(kpc * 1000, digits)} pc` : `${significant(kpc, digits)} kpc`;
}

// ---------------------------------------------------------------------------
// Fields

// The widths of a field that a zoom steps through (arcsec, times a power of ten). The server uses
// the same widths when it fits the field of a lens.
const ROUND_FIELDS = [1, 1.5, 2, 3, 4, 6, 8];

// The next width of a field, wider or narrower than the given one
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
