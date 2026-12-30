import { useMemo } from 'react';
import { useGalaxyExtra, type GalaxyExtra } from '@/entities/galaxy/queries';
import { extentOf } from '@/shared/lib/series';
import { frameAbout } from '@/shared/lib/sky';
import { unitText } from '@/shared/lib/units';
import { useLastAnswer } from '@/shared/lib/useLast';
import { velocityRange } from '@/shared/map/range';
import { useMapLook } from '@/shared/map/useMapLook';
import { CurvePlot } from '@/shared/plot/CurvePlot';
import type { ExtraContent } from './content';
import { useGalaxyViews } from './context';
import { KeptView } from './KeptView';
import { ViewMap } from './ViewMap';

// An extra output of the library: a map, or, of one with one axis, a curve
export function ExtraView({ of: { name, ids } }: { of: ExtraContent }) {
  const { galaxy } = useGalaxyViews();
  const output = useLastAnswer(useGalaxyExtra({ ...galaxy, name, ids, view: 'sky', size: 128 }));
  return (
    <KeptView answer={output}>
      {(extra) =>
        extra.shape.length === 1 ? <ExtraCurve extra={extra} /> : <ExtraMap extra={extra} />
      }
    </KeptView>
  );
}

// Such an output has a value for each of its elements, as for each ring
const ELEMENTS = { name: 'element', unit: '' };

function ExtraCurve({ extra: { output, values } }: { extra: GalaxyExtra }) {
  return (
    <CurvePlot
      curves={[
        { name: 'extra', label: output.title, colour: 'accent', values: Array.from(values) },
      ]}
      radius={Array.from(values, (_, i) => i)}
      unit={unitText(output.unit)}
      empty="No values"
      across={ELEMENTS}
    />
  );
}

function ExtraMap({ extra }: { extra: GalaxyExtra }) {
  const { zoomOf, kpcPerArcsec } = useGalaxyViews();
  const { output, values } = extra;
  const [ny, nx] = extra.shape;
  const { quantity } = output;
  const range = useMemo((): [number, number] => {
    const [low, high] = extentOf(values) ?? [0, 1];
    if (quantity === 'velocity' || quantity === 'dispersion') return velocityRange([low, high]);
    return [low, high === low ? low + 1 : high];
  }, [values, quantity]);
  const frame = useMemo(
    () => frameAbout(extra.centre, extra.pixel_scale, [nx, ny]),
    [extra, nx, ny],
  );
  const look = useMapLook([ny, nx], frame, undefined, zoomOf('sky'));
  return (
    <ViewMap
      look={look}
      map={{ values, unit: unitText(output.unit) }}
      colours={{
        range,
        diverging: quantity === 'velocity',
        stretchKey: `extra/${output.name}`,
      }}
      isRender
      label={output.title}
      kpcPerArcsec={kpcPerArcsec}
    />
  );
}
