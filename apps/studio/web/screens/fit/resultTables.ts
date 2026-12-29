// The results of fits as the tables of files (see csvText): the values of
// one, or of several side by side, and curves along the radius. The first
// row has the titles of the columns, with their units.
import type { Cell } from '../../components/csv';
import type { Curve } from '../../components/CurvePlot';
import type { ComparedValue, ResultValue } from './resultValues';

// The values of a result, a row each
export function valuesTable(values: ResultValue[]): Cell[][] {
  return [
    [
      'name',
      'title',
      'radius (arcsec)',
      'unit',
      'value',
      'lower error',
      'upper error',
      'min',
      'max',
      'state',
    ],
    ...values.map(({ element, title, radius, unit, value, below, above, min, max, state }) => [
      element,
      title,
      radius,
      unit,
      value,
      below,
      above,
      min,
      max,
      state,
    ]),
  ];
}

// The values of several results side by side, a row each; names: of the
// results, in the titles of their columns
export function comparedTable(rows: ComparedValue[], names: string[]): Cell[][] {
  return [
    [
      'name',
      'title',
      'radius (arcsec)',
      'unit',
      ...names.flatMap((name) => [
        `${name} value`,
        `${name} lower error`,
        `${name} upper error`,
        `${name} state`,
      ]),
    ],
    ...rows.map((row) => [
      row.name,
      row.title,
      row.radius,
      row.unit,
      ...row.values.flatMap((value) =>
        value ? [value.value, value.below, value.above, value.state] : [null, null, null, null],
      ),
    ]),
  ];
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
