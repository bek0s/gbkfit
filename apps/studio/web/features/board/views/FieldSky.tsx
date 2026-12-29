// The marks of the sky on the first map of a view: the beam of the observation,
// its PSF at half its maximum, a scale bar, and north and east.
import { psfEllipse } from '@/entities/observation/observationOptions';
import type { SetupObserved } from '@/shared/api/queries';
import type { SkyFrame } from '@/shared/lib/sky';
import { Compass, MapSky } from '@/shared/map/SkyMarks';

export function FieldSky({
  observed,
  frame,
}: {
  observed: SetupObserved;
  // (null: not known)
  frame: SkyFrame | null;
}) {
  if (frame === null) return null;
  const psf = psfEllipse(observed.psf);
  return (
    <>
      <MapSky sky={{ frame, beam: psf && { ...psf, name: 'PSF' } }} />
      <Compass rota={frame.rota} />
    </>
  );
}
