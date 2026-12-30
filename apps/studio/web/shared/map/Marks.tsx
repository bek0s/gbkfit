// The drawing over a map that holds its marks. The marks are placed in the pixels of the map. Their
// lines have the same width on the page at every zoom.
import type { ReactNode } from 'react';
import type { CutLine } from './cut';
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

// A box of pixels as a rectangle of the drawing. In the drawing y goes down, and on the map y goes
// up.
function useRect(box: Region) {
  const { shape } = useMapPixels();
  const [width, height] = sizeOf(box);
  return { x: box[0], y: shape[0] - 1 - box[3], width, height };
}

// The outline of a box of pixels, e.g. of a crop or of the picked pixel
export function BoxMark({ box }: { box: Region }) {
  return <rect className={styles.box} {...useRect(box)} />;
}

export function PixelMark({ at: [x, y] }: { at: Pixel }) {
  return <BoxMark box={[x, x, y, y]} />;
}

// The outline of the selected box: a light line on a dark halo, so that it can be seen on any map,
// by day and by night
export function SelectionMark({ box }: { box: Region }) {
  const rect = useRect(box);
  return (
    <>
      <rect className={styles.selectionHalo} {...rect} />
      <rect className={styles.selection} {...rect} />
    </>
  );
}

// Dims the map outside a box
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

// A line with a halo, which can be seen on the dark and on the light parts of a map. `path` is in
// the pixels of the map with y down, as contourPath gives it.
export function Contour({ path, colour }: { path: string; colour?: string }) {
  return (
    <g className={styles.contour} style={{ stroke: colour }}>
      <path className={styles.halo} d={path} />
      <path d={path} />
    </g>
  );
}

export function LineMark({ line }: { line: CutLine }) {
  const { shape } = useMapPixels();
  const [from, to] = line.map(([x, y]) => `${x + 0.5} ${shape[0] - y - 0.5}`);
  return <Contour path={`M${from}L${to}`} />;
}

// A cross at the pixel under the pointer. The pointer can be on this map or on another map of the
// same field. An exported figure leaves the cross out.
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
