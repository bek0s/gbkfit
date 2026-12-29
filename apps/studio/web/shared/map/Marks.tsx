// What is drawn over a map in its pixels, in one drawing: its lines are as wide
// on the page whatever the map is zoomed to.
import type { ReactNode } from 'react';
import type { Line } from './cut';
import styles from './Marks.module.css';
import { sizeOf, useMapPixels, type Pixel, type Region } from './pixels';

export function Marks({ children }: { children: ReactNode }) {
  const { shape, shown } = useMapPixels();
  const [x0, , , y1] = shown;
  return (
    <svg
      className={styles.marks}
      viewBox={[x0, shape[0] - 1 - y1, ...sizeOf(shown)].join(' ')}
      preserveAspectRatio="none"
      aria-hidden="true"
      data-drawing
    >
      {children}
    </svg>
  );
}

// The rectangle of a box in the drawing, where y goes down
function useRect(box: Region) {
  const { shape } = useMapPixels();
  const [width, height] = sizeOf(box);
  return { x: box[0], y: shape[0] - 1 - box[3], width, height };
}

// The outline of a box, e.g. of a crop or of a pixel picked
export function BoxMark({ box }: { box: Region }) {
  return <rect className={styles.box} {...useRect(box)} />;
}

export function PixelMark({ at: [x, y] }: { at: Pixel }) {
  return <BoxMark box={[x, x, y, y]} />;
}

// The box selected: light on a dark halo, to be seen on any map in either scheme
export function SelectionMark({ box }: { box: Region }) {
  const rect = useRect(box);
  return (
    <>
      <rect className={styles.selectionHalo} {...rect} />
      <rect className={styles.selection} {...rect} />
    </>
  );
}

// The map out of a box, dimmed
export function OutOf({ box }: { box: Region }) {
  const {
    shape: [ny, nx],
  } = useMapPixels();
  const { x, y, width, height } = useRect(box);
  return (
    <path
      className={styles.out}
      fillRule="evenodd"
      d={`M0 0H${nx}V${ny}H0Z M${x} ${y}h${width}v${height}h${-width}Z`}
    />
  );
}

// A line on a halo of the ground: seen on the dark parts of a map and on its
// light ones (path: in the pixels of the map, y down, as of contourPath)
export function Contour({ path, colour }: { path: string; colour?: string }) {
  return (
    <g className={styles.contour} style={{ stroke: colour }}>
      <path className={styles.halo} d={path} />
      <path d={path} />
    </g>
  );
}

export function LineMark({ line }: { line: Line }) {
  const { shape } = useMapPixels();
  const [from, to] = line.map(([x, y]) => `${x + 0.5} ${shape[0] - y - 0.5}`);
  return <Contour path={`M${from}L${to}`} />;
}

// The pixel under the pointer on another map of the same field, or on this one
// (null: none). A figure is without it.
export function Crosshair({ at }: { at: Pixel | null }) {
  const {
    shape: [ny, nx],
    shown: [x0, x1, y0, y1],
  } = useMapPixels();
  if (at === null || at[0] >= nx || at[1] >= ny) return null;
  const [x, y] = [at[0], ny - 1 - at[1]];
  return (
    <g data-export="skip">
      <path
        className={styles.cross}
        d={`M${x0} ${y + 0.5}H${x1 + 1}M${x + 0.5} ${ny - 1 - y1}V${ny - y0}`}
      />
      <rect className={styles.crossed} x={x} y={y} width={1} height={1} />
    </g>
  );
}
