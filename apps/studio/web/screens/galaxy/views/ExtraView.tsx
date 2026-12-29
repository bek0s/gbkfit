import { useMemo } from 'react';
import { useGalaxyExtra, type GalaxyExtra } from '@/entities/galaxy/queries';
import { extentOf } from '@/shared/lib/series';
import { frameAbout } from '@/shared/lib/sky';
import { unitText } from '@/shared/lib/units';
import { useLastAnswer } from '@/shared/lib/useLast';
import { useMapLook } from '@/shared/map/useMapLook';
import { CurvePlot } from '@/shared/plot/CurvePlot';
import type { ExtraContent } from './content';
import { useViews } from './context';
import { KeptView } from './KeptView';
import { ViewMap } from './ViewMap';

// An extra output of the library: a map, or, of one with one axis, a curve
export function ExtraView({ of: { name, ids } }: { of: ExtraContent }) {
  const { galaxy } = useViews();
  const output = useLastAnswer(useGalaxyExtra({ ...galaxy, name, ids, view: 'sky', size: 128 }));
  return (
    <KeptView answer={output}>
      {(extra) =>
        extra.shape.length === 1 ? (
          <ExtraCurve extra={extra} />
        ) : (
          <ExtraMap extra={extra} name={name} />
        )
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

function ExtraMap({ extra, name }: { extra: GalaxyExtra; name: string }) {
  const { zoomOf, kpcPerArcsec } = useViews();
  const [ny, nx] = extra.shape.slice(-2);
  const unit = unitText(extra.output.unit);
  const map = useMemo(() => {
    const values = asSeen(extra);
    const [low, high] = extentOf(values) ?? [0, 1];
    return { values, range: [low, high === low ? low + 1 : high] as [number, number] };
  }, [extra]);
  const frame = useMemo(
    () => frameAbout(extra.centre, extra.pixel_scale, [nx, ny]),
    [extra, nx, ny],
  );
  const look = useMapLook([ny, nx], frame, undefined, zoomOf('sky'));
  return (
    <ViewMap
      look={look}
      map={{ values: map.values, unit }}
      colours={{
        range: map.range,
        diverging: unit === 'km/s' && name.startsWith('v'),
        stretchKey: `extra/${name}`,
      }}
      isRender
      label={extra.output.title}
      kpcPerArcsec={kpcPerArcsec}
    />
  );
}

// The values of an image, or those of a cube summed along its depth
function asSeen({ shape, values }: GalaxyExtra): Float32Array {
  if (shape.length === 2) return values;
  const [, ny, nx] = shape;
  const sum = new Float32Array(nx * ny);
  values.forEach((value, i) => {
    if (Number.isFinite(value)) sum[i % sum.length] += value;
  });
  return sum;
}
