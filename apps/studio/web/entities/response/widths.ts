// The widths of the responses of instruments.
import type { PsfWidth } from '@/shared/api/contract';
import type { Ellipse } from '@/shared/lib/sky';

export const ellipseOf = (width: PsfWidth): Ellipse => ({
  major: width.fwhm_major,
  minor: width.fwhm_minor,
  angle: width.position_angle ?? 0,
});
