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

// The area between two lines, where both are known
export function bandPath(
  low: readonly Value[],
  high: readonly Value[],
  pointOf: (value: number, i: number) => Point,
): string {
  const both = low.flatMap((value, i) => (isKnown(value) && isKnown(high[i]) ? [i] : []));
  const line = (values: readonly Value[]) => both.map((i) => pointOf(values[i]!, i));
  return both.length > 1 ? `${pathThrough([...line(high), ...line(low).reverse()])}Z` : '';
}
