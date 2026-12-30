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

// The image plane of a lens, which shows the images of the source, or a map of the lens. The
// critical curves and the handles of the selected piece are drawn over it. Each other piece has a
// dot at its centre. A click on a dot selects the piece.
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
  // The light is shown with 3 decimals. It is 1 at the centre of the source.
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
