import { useCallback, useMemo } from 'react';
import { fieldsOf, lightOf, raysOf, type Source } from '@/entities/lens/deflection';
import type { LensDrawing } from '@/entities/lens/queries';
import { readable } from '@/shared/lib/format';
import { onScale } from '@/shared/map/scale';
import { Curves } from './Curves';
import type { CentreDot, Handles } from './handles';
import { HandleShapes } from './HandleShapes';
import styles from './ImagePlane.module.css';
import { COLOURS, CRITICAL, type Mode } from './modes';
import { Plane } from './Plane';

// The image plane of a lens: the images of the source, or a map of the lens, with its
// critical curves, the handles of the piece selected and the centres of the others, a dot
// each, which a click selects
export function ImagePlane({
  view,
  source,
  mode,
  hasCurves,
  handles,
  dots,
  onPick,
  onHandle,
}: {
  view: LensDrawing;
  source: Source;
  mode: Mode;
  hasCurves: boolean;
  handles: Handles | null;
  dots: CentreDot[];
  onPick: (piece: string) => void;
  onHandle: (name: string, value: number) => void;
}) {
  const { kappa, mu } = useMemo(() => fieldsOf(view), [view]);
  const rays = useMemo(() => raysOf(view), [view]);
  const valueAt = useCallback(
    (x: number, y: number) => {
      if (mode === 'images') return lightOf(source, ...rays(x, y));
      return mode === 'kappa' ? kappa(x, y) : mu(x, y);
    },
    [mode, source, rays, kappa, mu],
  );
  const { range, scale, diverging } = COLOURS[mode];
  const map = useCallback(
    (x: number, y: number) => {
      const on = onScale[scale];
      const [low, high] = range.map(on);
      return (on(valueAt(x, y)) - low) / (high - low);
    },
    [valueAt, range, scale],
  );
  // The light is read to a thousandth of that of the centre of the source
  const read = (x: number, y: number) =>
    mode === 'images'
      ? `light ${Number(valueAt(x, y).toFixed(3))}`
      : `${mode === 'mu' ? 'μ' : 'κ'} ${readable(valueAt(x, y), 3)}`;
  return (
    <Plane
      view={view}
      half={view.half_width}
      map={map}
      diverging={diverging}
      read={read}
      label="What the lens makes of the source"
    >
      {(place) => (
        <>
          {hasCurves && <Curves lines={view.critical} colour={CRITICAL} place={place} />}
          {dots.map(({ piece, x, y, colour }) => (
            <circle
              key={piece}
              className={styles.dot}
              cx={place.x(x)}
              cy={place.y(y)}
              r={6}
              style={{ fill: `var(--${colour})` }}
              onClick={() => onPick(piece)}
            >
              <title>Select {piece}</title>
            </circle>
          ))}
          {handles && (
            <HandleShapes
              handles={handles}
              half={view.half_width}
              place={place}
              onHandle={onHandle}
            />
          )}
        </>
      )}
    </Plane>
  );
}
