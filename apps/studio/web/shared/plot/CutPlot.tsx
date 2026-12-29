// A cut through a map (e.g. a PSF): the values of a row or a column of its
// pixels, as steps, each pixel as wide as on the map, so that a cut beside
// the map (over it, or at its side, vertical) lines up with it. It shows a
// window of the pixels (first and last, inclusive), as the map does, over a
// range of values, round ones of which hang about it: lines of several
// kinds (e.g. through the peak, and through a pixel), and marks at pixels
// (e.g. where the other cut of a pixel crosses it), and its width at a
// level (e.g. at half the peak of the cut through it: its FWHM). A vertical
// cut runs up, as the rows of a map do.
import type { Width } from '@/shared/lib/contour';
import { readable } from '@/shared/lib/format';

// (the room left above the top of its range, a fraction of the plot, so
// that a peak does not touch its edge)
const HEADROOM = 0.08;

// A line of a cut, of a kind (e.g. through the peak, or through a pixel
// clicked or under the pointer), which its colour and weight say
type CutLine = { values: (number | null)[]; kind: string };

export function CutPlot({
  lines,
  window: [i0, i1],
  limits: [low, high],
  size: [w, h],
  numbers,
  marks = [],
  width = null,
  vertical = false,
  label,
}: {
  // (drawn in their order, the last on top)
  lines: CutLine[];
  window: [number, number];
  limits: [number, number];
  // How wide and tall it is (px), and the values with a number
  size: [number, number];
  numbers: number[];
  // The pixels marked, each of a kind (e.g. where the other cut of a pixel
  // crosses this one)
  marks?: { at: number; kind: string }[];
  width?: Width | null;
  vertical?: boolean;
  label: string;
}) {
  const n = i1 - i0 + 1;
  // (where a pixel and a value are on the plot, along it and across it; a
  // point of it, and a line from one to another)
  const along = (i: number) => ((i - i0) / n) * (vertical ? h : w);
  const across = (value: number) =>
    (1 - HEADROOM) *
    Math.min(1, Math.max(0, (value - low) / (high - low || 1))) *
    (vertical ? w : h);
  const point = (u: number, v: number): [number, number] => (vertical ? [v, h - u] : [u, h - v]);
  const segment = (a: [number, number], b: [number, number]) => ({
    x1: a[0],
    y1: a[1],
    x2: b[0],
    y2: b[1],
  });
  // (each pixel a step from edge to edge; a pixel without a value breaks
  // the line)
  const runs = (values: (number | null)[]) => {
    const out: string[][] = [[]];
    for (let i = i0; i <= i1; i++) {
      const value = values[i];
      if (value === null || value === undefined || !Number.isFinite(value)) out.push([]);
      else
        out[out.length - 1].push(
          ...[i, i + 1].map((edge) =>
            point(along(edge), across(value))
              .map((x) => x.toFixed(1))
              .join(','),
          ),
        );
    }
    return out.filter((run) => run.length > 0).map((run) => run.join(' '));
  };
  return (
    <svg className="cut" width={w} height={h} role="img" aria-label={label}>
      <line className="axis" {...segment(point(0, 0), point(vertical ? h : w, 0))} />
      {numbers.map((value) =>
        vertical ? (
          <text key={value} x={across(value)} y={h + 16} textAnchor="middle">
            {readable(value, 3)}
          </text>
        ) : (
          <text key={value} x={-6} y={h - across(value) + 4} textAnchor="end">
            {readable(value, 3)}
          </text>
        ),
      )}
      {marks
        .filter(({ at }) => at >= i0 && at <= i1)
        .map(({ at, kind }) => (
          <line
            key={kind}
            className={`mark ${kind}`}
            {...segment(point(along(at + 0.5), 0), point(along(at + 0.5), vertical ? w : h))}
          />
        ))}
      {width !== null && (
        <line
          className="width"
          {...segment(
            point(along(width.from + 0.5), across(width.level)),
            point(along(width.to + 0.5), across(width.level)),
          )}
        />
      )}
      {lines.map(({ values, kind }) =>
        runs(values).map((points, i) => (
          <polyline key={`${kind}-${i}`} className={kind} points={points} />
        )),
      )}
    </svg>
  );
}
