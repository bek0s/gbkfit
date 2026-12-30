// The texts for the widths of the parts of an instrument, for the titles of their sections
import { readable } from '@/shared/lib/format';
import { isObject } from '@/shared/lib/options';
import type { Ellipse } from '@/shared/lib/sky';
import { velocityWidthText, widthsText } from '@/shared/lib/widthText';

// The FWHM of a PSF, with one number if the PSF is round, and how many pixels it covers. `pixel` is
// the size of a pixel (arcsec), or null if it is not known.
export function psfText(psf: Ellipse | null, pixel: number | null): string | null {
  if (psf === null) return null;
  const across = pixel === null ? '' : `, ${readable(psf.major / pixel, 2)} pixels`;
  return `FWHM ${widthsText(psf.major, psf.minor)}${across}`;
}

// The FWHM of an LSF (km/s), and how many channels it covers. `fwhm` is null if the LSF has none,
// e.g. for a Hanning smoothing. `channel` is the width of a channel (km/s), or null if it is not
// known.
export function lsfText(fwhm: number | null, channel: number | null): string {
  if (fwhm === null) return 'More than one peak';
  return `FWHM ${velocityWidthText(fwhm)}${channel === null ? '' : `, ${readable(fwhm / channel, 2)} channels`}`;
}

// The FWHM of a primary beam; null if it is not given
export function primaryBeamText(value: unknown): string | null {
  return isObject(value) && typeof value.fwhm === 'number'
    ? `FWHM ${readable(value.fwhm, 3)}″`
    : null;
}
