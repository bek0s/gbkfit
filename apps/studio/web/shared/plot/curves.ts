// The curves of a plot, and the scale for their values.
import type { CsvCell } from '@/shared/lib/csv';
import { extentOf, isKnown, type Value } from '@/shared/lib/series';
import { ticks } from './ticks';

type Values = (number | null)[];

export interface Curve {
  name: string;
  label: string;
  // For a curve of a component: the name of the component, which has one colour in the key, and the
  // kind of the curve, e.g. 'radial', which has one dash in the key
  group?: string;
  meaning?: string;
  // The name of a token, e.g. 'cat1', or a CSS colour
  colour: string;
  values: Values;
  dash?: string;
  width?: number;
  // The radii of the curve (arcsec), if they differ from those of the plot, e.g. for a curve
  // through rings
  radius?: Values;
  // A band around the curve, e.g. 1 sigma of a posterior
  band?: { low: Values; high: Values };
}

// The CSS colour of a curve from the name of a token or a CSS colour
export const cssOf = (colour: string): string =>
  /^(#|rgb|hsl|(var|color-mix)\()/.test(colour) ? colour : `var(--${colour})`;

// A logarithmic axis shows at most this many decades below its highest value
const LOG_DECADES = 5;

// A linear axis ends this factor above the highest value
const HEADROOM = 1.06;

export interface CurveScale {
  ticks: number[];
  // The place of a value, from 0 at the bottom of the plot to 1 at the top; null if the value has
  // no place, e.g. 0 on a logarithmic axis
  at: (value: Value) => number | null;
}

// The scale for the values of some curves; null if there is nothing to show. A linear scale
// includes 0. A logarithmic scale covers whole decades and ignores values that are not above 0.
export function scaleOf(curves: Curve[], isLog: boolean): CurveScale | null {
  if (isLog) return logScale(curves.flatMap(({ values }) => values));
  const all = curves.flatMap(({ values, band }) => [
    ...values,
    ...(band ? [...band.low, ...band.high] : []),
  ]);
  const [low, high] = extentOf([0, ...all]) ?? [0, 0];
  if (low === high) return null;
  const marks = ticks(low, high * HEADROOM, 4);
  const top = Math.max(high * HEADROOM, marks[marks.length - 1] ?? 0);
  return {
    ticks: marks,
    at: (value) => (isKnown(value) ? (value - low) / (top - low || 1) : null),
  };
}

function logScale(values: Values): CurveScale | null {
  const extent = extentOf(values.filter((value) => isKnown(value) && value > 0));
  if (extent === null) return null;
  const [lowest, highest] = extent.map(Math.log10);
  const last = Math.ceil(highest);
  const lowestShown = Math.max(Math.floor(lowest), last - LOG_DECADES);
  const first = lowestShown === last ? last - 1 : lowestShown;
  return {
    ticks: Array.from({ length: last - first + 1 }, (_, i) => 10 ** (first + i)),
    at: (value) =>
      isKnown(value) && value > 0
        ? (Math.log10(Math.max(value, 10 ** first)) - first) / (last - first)
        : null,
  };
}

// The curves as a table with a column for the radii and a column for each curve. A curve with a
// band has two more columns for the ends of the band. A curve with other radii has its own column
// of radii before it.
export function curvesTable(
  groups: { curves: Curve[]; unit: string }[],
  radius: (number | null)[],
): CsvCell[][] {
  const columns = [
    { title: 'radius (arcsec)', values: radius },
    ...groups.flatMap(({ curves, unit }) => {
      const titled = (name: string) => (unit ? `${name} (${unit})` : name);
      return curves.flatMap(({ name, values, band, radius: own = radius }) => [
        ...(own.join() === radius.join()
          ? []
          : [{ title: `${name} radius (arcsec)`, values: own }]),
        { title: titled(name), values },
        ...(band
          ? [
              { title: titled(`${name} low`), values: band.low },
              { title: titled(`${name} high`), values: band.high },
            ]
          : []),
      ]);
    }),
  ];
  const length = Math.max(...columns.map(({ values }) => values.length));
  return [
    columns.map(({ title }) => title),
    ...Array.from({ length }, (_, i) => columns.map(({ values }) => values[i] ?? null)),
  ];
}
