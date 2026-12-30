// The widths of what blurs and samples data, in words: PSFs, beams and pixels in arcsec,
// channels in km/s.
import { readable, significant } from './format';
import type { Ellipse } from './sky';

// Two widths are said as one if they differ by less than this fraction
const SAME = 0.01;

export const isRound = (a: number, b: number): boolean =>
  Math.abs(a - b) <= SAME * Math.max(Math.abs(a), Math.abs(b));

// The widths along two axes, e.g. of a PSF or of a pixel
export const widthsText = (a: number, b: number): string =>
  isRound(a, b) ? `${significant(a, 3)}″` : `${significant(a, 3)}″ × ${significant(b, 3)}″`;

// A beam, with the angle of its major axis if it has one
export const beamText = ({ major, minor, angle }: Ellipse): string =>
  isRound(major, minor)
    ? widthsText(major, minor)
    : `${widthsText(major, minor)} at ${readable(angle, 3)}°`;

// A width in velocity, which can be of channels of falling velocities
export const velocityWidthText = (width: number): string =>
  `${significant(Math.abs(width), 3)} km/s`;

// The channels of a cube, so many of a width (undefined: it is not known)
export const channelsText = (count: number, width: number | undefined): string =>
  width === undefined ? `${count}` : `${count} × ${velocityWidthText(width)}`;
