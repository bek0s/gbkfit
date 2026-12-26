// The pixels of a map on the sky, as the model measures positions there
// (arcsec, from a reference pixel, as xpos and ypos): their size and that
// pixel (x, y; 0-based); a pixel (x, y) is at (x - rpix) * step.

export interface SkyFrame {
  step: [number, number];
  rpix: [number, number];
}

// The frame of an array of the server (its step and reference pixel), if
// it has coordinates on the sky
export function frameOf(step: number[] | null | undefined, rpix: number[] | null | undefined): SkyFrame | null {
  if (!step || !rpix || step.length < 2 || rpix.length < 2 || !step[0] || !step[1]) return null;
  return { step: [step[0], step[1]], rpix: [rpix[0], rpix[1]] };
}

// The height of the pixels of a frame over their width, on the sky (1 if
// not known)
export function pixelRatio(frame: SkyFrame | null): number {
  return frame ? Math.abs(frame.step[1] / frame.step[0]) : 1;
}

// The direction on the pixels of a frame of a position angle on the sky
// (degrees, from +y towards -x), of a length of 1 pixel: that of the angle
// itself, if they are square, or not known
export function directionOf(pa: number, frame: SkyFrame | null): [number, number] {
  const angle = (pa * Math.PI) / 180;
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

// A field on the sky: its centre and its size (x, y; arcsec)
export interface SkyField {
  centre: [number, number];
  size: [number, number];
}

// The frame of a map of nx by ny pixels of a step about a centre (e.g. a
// render of a galaxy, about it)
export function frameAbout(centre: [number, number], step: number, [nx, ny]: [number, number]): SkyFrame {
  return { step: [step, step], rpix: [(nx - 1) / 2 - centre[0] / step, (ny - 1) / 2 - centre[1] / step] };
}

// The field of a map of nx by ny pixels of a frame
export function fieldOf({ step, rpix }: SkyFrame, [nx, ny]: [number, number]): SkyField {
  return {
    centre: [((nx - 1) / 2 - rpix[0]) * step[0], ((ny - 1) / 2 - rpix[1]) * step[1]],
    size: [nx * Math.abs(step[0]), ny * Math.abs(step[1])],
  };
}

// Whether two fields have some sky in common
export function overlap(a: SkyField, b: SkyField): boolean {
  return [0, 1].every((i) => Math.abs(a.centre[i] - b.centre[i]) < (a.size[i] + b.size[i]) / 2);
}
