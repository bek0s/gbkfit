import { pathThrough } from '@/shared/plot/path';
import styles from './Curves.module.css';
import type { PlaneScale } from './Plane';

// The critical curves or the caustics of a lens on a plane. Each curve is a list of positions.
export const Curves = ({
  lines,
  colour,
  place,
}: {
  lines: number[][][];
  // The name of a token
  colour: string;
  place: PlaneScale;
}) => (
  <path
    className={styles.curve}
    data-drawing
    d={lines.map((line) => pathThrough(line.map(([x, y]) => [place.x(x), place.y(y)]))).join('')}
    style={{ stroke: `var(--${colour})` }}
  />
);
