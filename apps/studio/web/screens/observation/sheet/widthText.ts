// The widths of the parts of an instrument in words, for the titles of their
// sections.
import { isObject } from '@/entities/library/schema';
import type { Ellipse } from '@/entities/observation/observationOptions';
import { readable } from '@/shared/lib/format';

// The FWHM of a PSF along its axes, one if it is round, and how many pixels of a
// size (arcsec; null: not known) it spans
export function psfText(psf: Ellipse | null, pixel: number | null): string | null {
  if (psf === null) return null;
  const isRound = Math.abs(psf.major - psf.minor) <= 1e-3 * psf.major;
  const across = pixel === null ? '' : `, ${readable(psf.major / pixel, 2)} pixels`;
  return `FWHM ${readable(psf.major, 3)}″${isRound ? '' : ` × ${readable(psf.minor, 3)}″`}${across}`;
}

// The FWHM of an LSF (km/s; null: it has none, e.g. a Hanning smoothing), and how
// many channels of a width (km/s; null: not known) it spans
export function lsfText(fwhm: number | null, channel: number | null): string {
  if (fwhm === null) return 'More than one peak';
  return `FWHM ${readable(fwhm, 3)} km/s${channel === null ? '' : `, ${readable(fwhm / channel, 2)} channels`}`;
}

// That of a primary beam, as given
export function beamText(value: unknown): string | null {
  return isObject(value) && typeof value.fwhm === 'number'
    ? `FWHM ${readable(value.fwhm, 3)}″`
    : null;
}
