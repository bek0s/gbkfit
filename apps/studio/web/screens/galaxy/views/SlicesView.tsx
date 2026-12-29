import { useMemo } from 'react';
import type { GalaxyVolume } from '@/entities/galaxy/queries';
import { significant } from '@/shared/lib/format';
import { frameAbout, lengthText } from '@/shared/lib/sky';
import { MapPanel } from '@/shared/map/MapPanel';
import { SelectTools } from '@/shared/map/MapTools';
import { useMapLook } from '@/shared/map/useMapLook';
import { useViews } from './context';
import { KeptView } from './KeptView';
import { lightOn } from './light';
import { PaneTools } from './paneTools';
import styles from './SlicesView.module.css';
import { useVolume } from './useVolume';

// The light of the galaxy at its plane and at two heights above it, side by side in one range
// of colours, so that it shows how the light falls off with height. What is zoomed or selected
// on one is on all.
export const SlicesView = () => (
  <KeptView answer={useVolume()}>{(volume) => <Slices volume={volume} />}</KeptView>
);

const ORIGIN: [number, number] = [0, 0];

function Slices({ volume }: { volume: GalaxyVolume }) {
  const { whole, scale, zoomOf, kpcPerArcsec } = useViews();
  const { slices, light } = useMemo(() => {
    const slices = slicesOf(volume);
    const light = lightOn(scale, Math.max(0, ...slices.map(({ values }) => peakOf(values))));
    return { slices: slices.map((each) => ({ ...each, shown: each.values.map(light.on) })), light };
  }, [volume, scale]);
  const [, ny, nx] = volume.shape;
  const centre = whole?.centre ?? ORIGIN;
  const frame = useMemo(
    () => frameAbout(centre, volume.pixel_scale, [nx, ny]),
    [centre, volume.pixel_scale, nx, ny],
  );
  const look = useMapLook([ny, nx], frame, undefined, zoomOf('face-on'));
  return (
    <div className={styles.slices}>
      {slices.map(({ height, values, shown }, i) => {
        const at = `z = ${heightText(height, kpcPerArcsec)}`;
        return (
          <MapPanel
            // Each is one map, at whatever height the light has fallen to its fraction
            key={i}
            look={look}
            title={at}
            map={{ values: shown, read: values, unit: '' }}
            colours={{
              range: light.range,
              bar: { range: light.bar, scale },
              stretchKey: 'light',
            }}
            isRender
            label={`The light at ${at}`}
            kpcPerArcsec={kpcPerArcsec}
          />
        );
      })}
      <PaneTools>
        <SelectTools look={look} />
      </PaneTools>
    </div>
  );
}

// The fractions of the light of the plane that that of the slices above it falls to
const FRACTIONS = [0.5, 0.1];

// The slices of a volume: its plane, then the first above it with each fraction of its light,
// or the last. Height: above the plane, in arcsec.
function slicesOf(volume: GalaxyVolume): { height: number; values: Float32Array }[] {
  const [nz, ny, nx] = volume.shape;
  const plane = Math.round(Math.min(Math.max(volume.plane, 0), nz - 1));
  const sliceAt = (z: number) => volume.values.subarray(z * nx * ny, (z + 1) * nx * ny);
  const lights = Array.from({ length: nz }, (_, z) =>
    sliceAt(z).reduce((sum, value) => sum + Math.max(0, value), 0),
  );
  const fallenTo = (fraction: number) => {
    const z = lights.findIndex((light, z) => z > plane && light <= fraction * lights[plane]);
    return z === -1 ? nz - 1 : z;
  };
  return [...new Set([plane, ...FRACTIONS.map(fallenTo)])].map((z) => ({
    height: (z - plane) * volume.depth_scale,
    values: sliceAt(z),
  }));
}

const peakOf = (values: Float32Array) =>
  values.reduce((peak, value) => (value > peak ? value : peak), 0);

const heightText = (height: number, kpcPerArcsec: number | null) => {
  if (height === 0) return '0';
  return kpcPerArcsec === null ? `${significant(height, 3)}″` : lengthText(height * kpcPerArcsec);
};
