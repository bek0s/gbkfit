// The slit of an observation, for its picture (see ObservationPicture): the direction of the slit
// on the sky, its spectra and its outline.
import type { Slit } from '@/shared/api/contract';
import { directionOf } from '@/shared/lib/sky';

// The spectra along a slit. `values` has a row of positions (arcsec along the slit) for each
// channel (km/s).
export interface SlitSpectra {
  values: Float32Array;
  positions: number[];
  velocities: number[];
  unit: string;
}

// The direction on the sky in which the positions along a slit increase, with x to the west and y
// to the north
const wayOf = ({ position_angle: angle }: Slit) => directionOf(angle, null);

// The spectra along a slit with their positions, which are measured from the reference pixel of the
// slit
export function slitSpectra(
  spectra: Omit<SlitSpectra, 'positions'> | undefined,
  slit: Slit,
): SlitSpectra | undefined {
  if (!spectra) return undefined;
  const { values, velocities, unit } = spectra;
  const n = values.length / velocities.length;
  const [x, y] = wayOf(slit);
  const middle = x * slit.centre[0] + y * slit.centre[1];
  return {
    values,
    velocities,
    unit,
    positions: Array.from({ length: n }, (_, i) => middle + (slit.length / n) * (i - (n - 1) / 2)),
  };
}

// The outline of a slit as an SVG path, from its centre (see SkyPlane)
export function slitOutline(slit: Slit): string {
  const [x, y] = wayOf(slit);
  const [a, b] = [slit.length / 2, slit.width / 2];
  const corner = (along: number, across: number) =>
    `${along * a * x - across * b * y} ${along * a * y + across * b * x}`;
  return `M${corner(-1, -1)}L${corner(1, -1)}L${corner(1, 1)}L${corner(-1, 1)}Z`;
}
