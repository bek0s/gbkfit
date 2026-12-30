// The marks of the sky on the first map of a view: the PSF of the observation at half its maximum,
// a scale bar, and the directions of north and east
import type { PsfWidth } from '@/shared/api/contract';
import type { SkyFrame } from '@/shared/lib/sky';
import { Compass, MapSky } from '@/shared/map/SkyMarks';

export function FieldSky({
  psf,
  frame,
}: {
  // Null if the observation has none, or if it is not known
  psf: PsfWidth | null;
  // Null if it is not known
  frame: SkyFrame | null;
}) {
  if (frame === null) return null;
  return (
    <>
      <MapSky
        sky={{
          frame,
          beam: psf && {
            major: psf.fwhm_major,
            minor: psf.fwhm_minor,
            angle: psf.position_angle ?? 0,
            name: 'PSF',
          },
        }}
      />
      <Compass rota={frame.rota} />
    </>
  );
}
