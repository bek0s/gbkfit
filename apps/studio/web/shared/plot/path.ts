// The paths of the curves of a plot, for the d of an SVG path, to a tenth of
// a pixel.
import { isKnown, type Value } from '@/shared/lib/series';

type Point = readonly [x: number, y: number];

const written = ([x, y]: Point) => `${x.toFixed(1)},${y.toFixed(1)}`;

// A line through points
export function pathThrough(points: Point[]): string {
  return points.length ? `M${points.map(written).join('L')}` : '';
}

// Pieces of a line, one of each value, broken where a value is not known
function broken(values: readonly Value[], pieceOf: (value: number, i: number) => Point[]): string {
  return values
    .map((value, i) => {
      if (!isKnown(value)) return '';
      const piece = pieceOf(value, i).map(written).join('L');
      return `${isKnown(values[i - 1]) ? 'L' : 'M'}${piece}`;
    })
    .join('');
}

// The values as a line from one to the next
export function linePath(values: readonly Value[], pointOf: (value: number, i: number) => Point) {
  return broken(values, (value, i) => [pointOf(value, i)]);
}

// The values as steps, each from one end of its bin to the other
export function stepPath(
  values: readonly Value[],
  endsOf: (value: number, i: number) => [Point, Point],
): string {
  return broken(values, endsOf);
}

// The area between two lines, broken where either is not known
export function bandPath(
  low: readonly Value[],
  high: readonly Value[],
  pointOf: (value: number, i: number) => Point,
): string {
  // Those in a row where both are known
  const runs: number[][] = [];
  low.forEach((value, i) => {
    if (!isKnown(value) || !isKnown(high[i])) return;
    if (runs.at(-1)?.at(-1) === i - 1) runs.at(-1)!.push(i);
    else runs.push([i]);
  });
  const area = (run: number[]) => {
    const line = (values: readonly Value[]) => run.map((i) => pointOf(values[i]!, i));
    return `${pathThrough([...line(high), ...line(low).reverse()])}Z`;
  };
  return runs
    .filter((run) => run.length > 1)
    .map(area)
    .join('');
}
