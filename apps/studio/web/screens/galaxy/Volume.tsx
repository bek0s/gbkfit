// The light of a galaxy in 3d (see the server's /views/galaxy-volume),
// face-on so that z is along its axis: as slices along z (its plane, and
// two heights above it), each a map of the light at that height (see
// MapPanel) on one range of colours, so that the light falling off with
// height shows; and as a volume to turn (see Volume3D, loaded only as it is
// shown).
import { lazy, Suspense, useMemo } from 'react';
import type { GalaxyVolume } from '../../api/queries';
import type { Scale } from '../../components/ColourBar';
import { significant } from '../../components/format';
import { MapPanel, SelectTools, useMapLook } from '../../components/MapPanel';
import type { KeptZoom } from '../../components/MapView';
import { frameAbout } from '../../components/sky';
import { lengthText } from '../../components/SkyMarks';
import { lightOn } from './light';
import { PaneTools } from './paneTools';
import { ViewError } from './ViewError';

const Volume3D = lazy(() => import('./Volume3D'));

// The volume in 3d, to turn, as it loads
export function VolumeView({
  volume,
  error,
}: {
  volume: GalaxyVolume | undefined;
  error: Error | null;
}) {
  if (error) return <ViewError message={error.message} />;
  if (!volume) return <div className="gx-map-wait" />;
  return (
    <Suspense fallback={<div className="gx-map-wait" />}>
      <Volume3D volume={volume} />
    </Suspense>
  );
}

interface SlicesProps {
  // The scale of the light, and the part of the slices shown, which the
  // views share
  scale: Scale;
  zoom: KeptZoom;
  // The centre of the galaxy on the sky (x, y; arcsec)
  centre: [number, number];
  // The length of an arcsec at the galaxy (kpc), if known
  kpcPerArcsec: number | null;
}

export function Slices({
  volume,
  error,
  ...rest
}: SlicesProps & { volume: GalaxyVolume | undefined; error: Error | null }) {
  if (error) return <ViewError message={error.message} />;
  if (!volume) return <div className="gx-map-wait" />;
  return <SlicesOf volume={volume} {...rest} />;
}

// Slices of the volume along z: at its plane, and at the two heights above
// it where the light of a plane falls to a half and to a tenth of that of
// its plane, side by side; what is zoomed or selected on one is on all
function SlicesOf({
  volume,
  scale,
  zoom,
  centre,
  kpcPerArcsec,
}: SlicesProps & { volume: GalaxyVolume }) {
  const [nz, ny, nx] = volume.shape;
  const zero = Math.round(Math.min(Math.max(volume.zero, 0), nz - 1));
  const { slices, light } = useMemo(() => {
    const planeAt = (z: number) => volume.values.subarray(z * nx * ny, (z + 1) * nx * ny);
    const totals = Array.from({ length: nz }, (_, z) =>
      planeAt(z).reduce((sum, v) => sum + Math.max(0, v), 0),
    );
    const above = (fraction: number) => {
      for (let z = zero + 1; z < nz; z++) if (totals[z] <= fraction * totals[zero]) return z;
      return nz - 1;
    };
    const planes = nz > 1 ? [...new Set([zero, above(0.5), above(0.1)])] : [zero];
    const light = lightOn(
      scale,
      Math.max(0, ...planes.map((z) => planeAt(z).reduce((peak, v) => (v > peak ? v : peak), 0))),
    );
    return {
      slices: planes.map((z) => ({ z, values: planeAt(z), shown: planeAt(z).map(light.on) })),
      light,
    };
  }, [volume, scale, zero, nx, ny, nz]);
  const frame = useMemo(
    () => frameAbout(centre, volume.step, [nx, ny]),
    [centre, volume.step, nx, ny],
  );
  const look = useMapLook([ny, nx], frame, undefined, zoom);
  const heightText = (z: number) => {
    const height = (z - zero) * volume.depthStep;
    return z === zero
      ? '0'
      : kpcPerArcsec === null
        ? `${significant(height, 3)}″`
        : lengthText(height * kpcPerArcsec);
  };
  return (
    <div className="gx-slices">
      {slices.map(({ z, values, shown }) => (
        <MapPanel
          key={z}
          look={look}
          title={`z = ${heightText(z)}`}
          values={shown}
          read={values}
          range={light.range}
          bar={light.bar}
          scale={scale}
          unit=""
          stretchKey="light"
          pixels={false}
          smooth
          label={`The light at z = ${heightText(z)}`}
          kpcPerArcsec={kpcPerArcsec}
        />
      ))}
      <PaneTools>
        <SelectTools look={look} />
      </PaneTools>
    </div>
  );
}
