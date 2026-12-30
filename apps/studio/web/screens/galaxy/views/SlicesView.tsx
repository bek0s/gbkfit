import { useMemo } from 'react';
import { type GalaxySlices, useGalaxySlices } from '@/entities/galaxy/queries';
import { significant } from '@/shared/lib/format';
import { frameAbout, lengthText } from '@/shared/lib/sky';
import { useLastAnswer } from '@/shared/lib/useLast';
import { MapPanel } from '@/shared/map/MapPanel';
import { SelectTools } from '@/shared/map/MapTools';
import { useMapLook } from '@/shared/map/useMapLook';
import { useGalaxyViews } from './context';
import { KeptView } from './KeptView';
import { lightOn } from './light';
import { PaneTools } from './paneTools';
import styles from './SlicesView.module.css';

// The number of pixels across a slice
const PIXELS = 160;

// The light in the plane of the galaxy and at two heights above it, with the same colours, to show
// how the light falls off with height. The maps share their zoom and their selection.
export function SlicesView() {
  const { galaxy, isolated } = useGalaxyViews();
  const answer = useLastAnswer(useGalaxySlices({ ...galaxy, component: isolated, size: PIXELS }));
  return <KeptView answer={answer}>{(drawn) => <Slices drawn={drawn} />}</KeptView>;
}

function Slices({ drawn: { slices, shape, pixel_scale, centre } }: { drawn: GalaxySlices }) {
  const { scale, zoomOf, kpcPerArcsec } = useGalaxyViews();
  const { drawn, light } = useMemo(() => {
    const light = lightOn(scale, Math.max(0, ...slices.map(({ values }) => peakOf(values))));
    return { drawn: slices.map((each) => ({ ...each, shown: each.values.map(light.on) })), light };
  }, [slices, scale]);
  const frame = useMemo(() => {
    const [ny, nx] = shape;
    return frameAbout(centre, pixel_scale, [nx, ny]);
  }, [centre, pixel_scale, shape]);
  const look = useMapLook(shape, frame, undefined, zoomOf('face-on'));
  return (
    <div className={styles.slices}>
      {drawn.map(({ height, values, shown }, i) => {
        const at = `z = ${heightText(height, kpcPerArcsec)}`;
        return (
          <MapPanel
            // The key is the position, because the height of a slice changes with the light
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
