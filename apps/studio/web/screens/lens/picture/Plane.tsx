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

// Converts positions on the sky (arcsec) to places on the drawn plane (px from its top left corner)
export interface PlaneScale {
  width: number;
  x: (x: number) => number;
  y: (y: number) => number;
  length: (arcsec: number) => number;
  // The position under a pointer (arcsec)
  under: (pointer: { clientX: number; clientY: number }) => Position;
}

// The number of pixels along each side of the map
const PIXELS = 300;

// The space for a number along an edge, and the smallest distance of a number from the ends of the
// edge (px)
const ROOM = 70;
const END = 12;

// The image plane or the source plane of a lens. North is up and east is left, so that +x is west.
// It has a map, the shapes over the map, a scale bar and a compass, and the positions along its
// left and lower edges. The status bar shows the position under the pointer and the value of the
// map there.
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
  // The half-width of the field (arcsec). Its centre is that of the view.
  half: number;
  // The place of a position in the colour ramp, from 0 to 1
  map: (x: number, y: number) => number;
  diverging?: boolean;
  read?: (x: number, y: number) => string;
  label: string;
  title?: string;
  // Called with the position of a press anywhere on the plane, and then during the drag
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
