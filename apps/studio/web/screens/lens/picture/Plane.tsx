import { useElementSize } from '@mantine/hooks';
import { useEffect, useRef, useState, type ReactNode } from 'react';
import type { LensDrawing } from '@/entities/lens/queries';
import { useRamp } from '@/shared/design/ramp';
import { useTokens } from '@/shared/design/tokens';
import { fmt, readable } from '@/shared/lib/format';
import { setInk } from '@/shared/map/ink';
import { paintRaster } from '@/shared/map/paint';
import { barLength, Compass, ScaleBar } from '@/shared/map/SkyMarks';
import { ticks } from '@/shared/plot/ticks';
import { InSlot } from '@/shared/ui/slots';
import styles from './Plane.module.css';

export type Position = [x: number, y: number];

// Where things are on a plane as it is drawn, px from its top left corner
export interface PlaneScale {
  width: number;
  x: (x: number) => number;
  y: (y: number) => number;
  length: (arcsec: number) => number;
  // The position under a pointer, arcsec
  under: (pointer: { clientX: number; clientY: number }) => Position;
}

// The pixels across the map
const PIXELS = 300;

// The room of a number along the edges, and how far one is at least from their ends (px)
const ROOM = 70;
const END = 12;

// The image plane or the source plane of a lens, north up and east left, so that +x is
// west: a map, what is drawn over it, the marks of the sky, and the positions along its
// left and lower edges. The position under the pointer reads in the bar at the foot, with
// what the map has there.
export function Plane({
  view,
  half,
  map,
  diverging = false,
  read,
  label,
  title,
  onDrag,
  children,
}: {
  view: LensDrawing;
  // The half-width of its field, about the centre of the view
  half: number;
  // Where a position is on the ramp of the colours, from 0 to 1
  map: (x: number, y: number) => number;
  diverging?: boolean;
  read?: (x: number, y: number) => string;
  label: string;
  title?: string;
  // Takes the position of a press anywhere on it, and of the drag from there
  onDrag?: (position: Position) => void;
  children: (place: PlaneScale) => ReactNode;
}) {
  const [cx, cy] = view.centre;
  const { ref, width } = useElementSize();
  const canvas = useRef<HTMLCanvasElement>(null);
  const [pointer, setPointer] = useState<Position | null>(null);
  const ramp = useRamp(diverging);
  const tokens = useTokens();
  useEffect(() => {
    const step = (2 * half) / PIXELS;
    const values = Float64Array.from({ length: PIXELS ** 2 }, (_, k) => {
      const [i, j] = [k % PIXELS, Math.floor(k / PIXELS)];
      return map(cx - half + (i + 0.5) * step, cy - half + (j + 0.5) * step);
    });
    paintRaster(canvas.current!, { values, nx: PIXELS, ny: PIXELS }, { ramp, range: [0, 1] });
    setInk(canvas.current!, tokens);
  }, [map, ramp, tokens, half, cx, cy]);

  const place: PlaneScale = {
    width,
    x: (x) => ((x - cx + half) / (2 * half)) * width,
    y: (y) => ((cy + half - y) / (2 * half)) * width,
    length: (arcsec) => (arcsec / (2 * half)) * width,
    under: ({ clientX, clientY }) => {
      const box = canvas.current!.getBoundingClientRect();
      return [
        cx - half + ((clientX - box.left) / box.width) * 2 * half,
        cy + half - ((clientY - box.top) / box.height) * 2 * half,
      ];
    },
  };
  const numbers = (centre: number, at: (value: number) => number) =>
    ticks(centre - half, centre + half, Math.max(2, Math.floor(width / ROOM))).filter(
      (value) => at(value) > END && at(value) < width - END,
    );
  return (
    <div
      className={styles.plane}
      ref={ref}
      title={title}
      data-drags={onDrag !== undefined || undefined}
      onPointerDown={
        onDrag &&
        ((event) => {
          event.preventDefault();
          event.currentTarget.setPointerCapture(event.pointerId);
          onDrag(place.under(event));
        })
      }
      onPointerMove={(event) => {
        setPointer(place.under(event));
        if (event.buttons & 1) onDrag?.(place.under(event));
      }}
      onPointerLeave={() => setPointer(null)}
    >
      <canvas ref={canvas} aria-label={label} data-drawing />
      {width > 0 && (
        <>
          {numbers(cx, place.x).map((x) => (
            <span key={x} className={styles.number} data-axis="x" style={{ left: place.x(x) }}>
              {readable(x, 3)}″
            </span>
          ))}
          {numbers(cy, place.y).map((y) => (
            <span key={y} className={styles.number} data-axis="y" style={{ top: place.y(y) }}>
              {readable(y, 3)}″
            </span>
          ))}
          <svg className={styles.over} width={width} height={width}>
            {children(place)}
          </svg>
        </>
      )}
      <ScaleBar length={barLength(view.half_width)} half={half} />
      <Compass />
      {pointer && (
        <InSlot name="readout">
          ({fmt(pointer[0])}″, {fmt(pointer[1])}″){read && ` · ${read(...pointer)}`}
        </InSlot>
      )}
    </div>
  );
}
