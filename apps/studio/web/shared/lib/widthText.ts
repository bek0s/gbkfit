// The widths of PSFs, beams, pixels and channels as texts. The widths of channels are in km/s, the
// others in arcsec.
import { readable, significant } from './format';
import type { Ellipse } from './sky';

// Two widths that differ by less than this fraction are written as one
const SAME = 0.01;

// Whether two widths are so close that the shape is round
export const isRound = (a: number, b: number): boolean =>
  Math.abs(a - b) <= SAME * Math.max(Math.abs(a), Math.abs(b));

// The widths along the two axes of a PSF or a pixel
export const widthsText = (a: number, b: number): string =>
  isRound(a, b) ? `${significant(a, 3)}″` : `${significant(a, 3)}″ × ${significant(b, 3)}″`;

// The widths of a beam, and the angle of its major axis if the beam is not round
export const beamText = ({ major, minor, angle }: Ellipse): string =>
  isRound(major, minor)
    ? widthsText(major, minor)
    : `${widthsText(major, minor)} at ${readable(angle, 3)}°`;

// A width in velocity. The width is negative where velocities fall along the channels.
export const velocityWidthText = (width: number): string =>
  `${significant(Math.abs(width), 3)} km/s`;

// The number of the channels of a cube and the width of one channel; the number alone if the width
// is not known
export const channelsText = (count: number, width: number | undefined): string =>
  width === undefined ? `${count}` : `${count} × ${velocityWidthText(width)}`;
