import { useMemo } from 'react';
import type { GalaxyVolume } from '@/entities/galaxy/queries';
import { significant } from '@/shared/lib/format';
import { frameAbout, lengthText } from '@/shared/lib/sky';
import { MapPanel } from '@/shared/map/MapPanel';
import { SelectTools } from '@/shared/map/MapTools';
import { useMapLook } from '@/shared/map/useMapLook';
import { useGalaxyViews } from './context';
import { KeptView } from './KeptView';
import { lightOn } from './light';
import { PaneTools } from './paneTools';
import { slicesOf } from './slices';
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
  const { whole, scale, zoomOf, kpcPerArcsec } = useGalaxyViews();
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

const peakOf = (values: Float32Array) =>
  values.reduce((peak, value) => (value > peak ? value : peak), 0);

const heightText = (height: number, kpcPerArcsec: number | null) => {
  if (height === 0) return '0';
  return kpcPerArcsec === null ? `${significant(height, 3)}″` : lengthText(height * kpcPerArcsec);
};
