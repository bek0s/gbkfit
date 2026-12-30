// A cut through a map, e.g. of a PSF: the values of one row or one column of pixels, drawn as
// steps. The steps are as wide as the pixels of the map, so a cut over the map or at its side lines
// up with it. A vertical cut runs upwards, as the rows of a map do.
import type { Width } from '@/shared/lib/contour';
import { readable } from '@/shared/lib/format';
import { AxisText } from './Axes';
import styles from './CutPlot.module.css';
import { stepPath } from './path';

// The space over the highest value, as a fraction of the plot, so that a peak does not touch the
// edge
const HEADROOM = 0.08;

// Where a cut goes through the map: the peak, a clicked pixel, or the pixel under the pointer. A
// cut that stays longer is drawn stronger.
export type CutKind = 'peak' | 'pinned' | 'hover';

type Point = [x: number, y: number];

export function CutPlot({
  lines,
  shown: [first, last],
  limits: [low, high],
  size: [width, height],
  numbers,
  marks = [],
  level = null,
  isVertical = false,
  label,
}: {
  // The last line is drawn on top
  lines: { values: (number | null)[]; kind: CutKind }[];
  // The first and the last pixel that the plot shows
  shown: [first: number, last: number];
  limits: [low: number, high: number];
  // The size of the plot (px)
  size: [width: number, height: number];
  // The values that are written beside the plot
  numbers: number[];
  // The marked pixels, e.g. where another cut crosses this one
  marks?: { at: number; kind: CutKind }[];
  // The width of the profile at a level, e.g. at half its peak
  level?: Width | null;
  isVertical?: boolean;
  label: string;
}) {
  const [length, depth] = isVertical ? [height, width] : [width, height];
  const along = (pixel: number) => ((pixel - first) / (last - first + 1)) * length;
  const across = (value: number) =>
    (1 - HEADROOM) * Math.min(1, Math.max(0, (value - low) / (high - low || 1))) * depth;
  const point = (u: number, v: number): Point => (isVertical ? [v, height - u] : [u, height - v]);
  const segment = ([x1, y1]: Point, [x2, y2]: Point) => ({ x1, y1, x2, y2 });
  return (
    <svg
      className={styles.cut}
      width={width}
      height={height}
      role="img"
      aria-label={label}
      data-drawing
    >
      <line className={styles.axis} {...segment(point(0, 0), point(length, 0))} />
      {numbers.map((value) => {
        const [x, y] = point(0, across(value));
        return isVertical ? (
          <AxisText key={value} x={x} y={y + 16} textAnchor="middle">
            {readable(value, 3)}
          </AxisText>
        ) : (
          <AxisText key={value} x={x - 6} y={y + 4} textAnchor="end">
            {readable(value, 3)}
          </AxisText>
        );
      })}
      {marks
        .filter(({ at }) => at >= first && at <= last)
        .map(({ at, kind }) => (
          <line
            key={kind}
            className={styles.mark}
            data-kind={kind}
            {...segment(point(along(at + 0.5), 0), point(along(at + 0.5), depth))}
          />
        ))}
      {level && (
        <line
          className={styles.level}
          {...segment(
            point(along(level.from + 0.5), across(level.level)),
            point(along(level.to + 0.5), across(level.level)),
          )}
        />
      )}
      {lines.map(({ values, kind }) => (
        <path
          key={kind}
          className={styles.line}
          data-kind={kind}
          d={stepPath(
            values.map((value, i) => (i >= first && i <= last ? value : null)),
            (value, i) => [point(along(i), across(value)), point(along(i + 1), across(value))],
          )}
        />
      ))}
    </svg>
  );
}
