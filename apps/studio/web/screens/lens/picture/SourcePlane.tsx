import { useCallback } from 'react';
import { lightOf, type Source } from '@/entities/lens/deflection';
import type { LensDrawing } from '@/entities/lens/queries';
import { snap } from '@/shared/lib/values';
import { Curves } from './Curves';
import { Knob } from './Knob';
import { CAUSTIC } from './modes';
import { Plane } from './Plane';

// The source plane of a lens, half as wide as the image plane: the test source, which a
// drag moves, and the caustics
export function SourcePlane({
  view,
  source,
  hasCurves,
  onSource,
}: {
  view: LensDrawing;
  source: Source;
  hasCurves: boolean;
  onSource: (source: Source) => void;
}) {
  const half = view.half_width / 2;
  const map = useCallback((x: number, y: number) => lightOf(source, x, y), [source]);
  const rounded = (value: number) => snap(value, [0, 2 * half]);
  return (
    <Plane
      view={view}
      half={half}
      map={map}
      label="The source"
      title="Drag to move the test source"
      onDrag={([x, y]) => onSource({ ...source, x: rounded(x), y: rounded(y) })}
    >
      {(place) => (
        <>
          {hasCurves && <Curves lines={view.caustics} colour={CAUSTIC} place={place} />}
          <Knob at={[source.x, source.y]} place={place} radius={6} />
        </>
      )}
    </Plane>
  );
}
