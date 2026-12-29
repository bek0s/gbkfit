// The slit of an observation (as the server's /observations/sampling says
// it) in its picture (see Picture): the way along it on the sky, the
// positions of its spectra, and its lines.
import type { ObservationSampling } from '../../api/queries';
import type { SlitSpectra } from './SlitPlane';

type Slit = NonNullable<ObservationSampling['slit']>;

// The way the positions along a slit increase, on the sky (x to the west, y
// to the north)
function wayOf({ angle }: Slit): [number, number] {
  return [-Math.sin((angle * Math.PI) / 180), Math.cos((angle * Math.PI) / 180)];
}

// The spectra along a slit, at their positions: from its reference pixel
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

// The lines of a slit, from its centre (see SkyPlane)
export function slitOutline(slit: Slit): string {
  const [x, y] = wayOf(slit);
  const [a, b] = [slit.length / 2, slit.width / 2];
  const corner = (along: number, across: number) =>
    `${along * a * x - across * b * y} ${along * a * y + across * b * x}`;
  return `M${corner(-1, -1)}L${corner(1, -1)}L${corner(1, 1)}L${corner(-1, 1)}Z`;
}
