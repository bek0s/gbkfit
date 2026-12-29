// Curves on one plot, and the scales that hold them.
import type { Cell } from '@/shared/lib/csv';
import { extentOf, isKnown, type Value } from '@/shared/lib/series';
import { ticks } from './ticks';

type Values = (number | null)[];

export interface Curve {
  name: string;
  label: string;
  // Of a curve of a component: the component (its colour in the key), and what the
  // curve is of it (its dash in the key, e.g. 'radial')
  group?: string;
  meaning?: string;
  // A token (e.g. 'cat1'), or a colour of CSS
  colour: string;
  values: Values;
  dash?: string;
  width?: number;
  // Its own radii (arcsec), if not those of the plot (e.g. of rings)
  radius?: Values;
  // A band about it at its radii, e.g. of 1 sigma of a posterior
  band?: { low: Values; high: Values };
}

// The colour of CSS of a curve: of its token, or as given
export const cssOf = (colour: string): string =>
  /^(#|rgb|hsl|(var|color-mix)\()/.test(colour) ? colour : `var(--${colour})`;

// The most decades of a logarithmic axis, below its highest value
const LOG_DECADES = 5;

// The room over the highest value of a linear one, of its range from 0
const HEADROOM = 1.06;

export interface CurveScale {
  ticks: number[];
  // Where a value is from the bottom of the plot to its top, 0 to 1 (null: it has
  // no place, as one of 0 on a logarithmic axis)
  at: (value: Value) => number | null;
}

// The scale of the values of curves, with 0 in it, or, of a logarithmic one, of
// the decades of those above 0 (null: they have none to show)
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

// Curves, those of a unit ('': none) together, a column each after that of
// the radii, and after each the ends of its band, if it has one; a curve at
// radii of its own has these before it
export function curvesTable(
  groups: { curves: Curve[]; unit: string }[],
  radius: (number | null)[],
): Cell[][] {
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
