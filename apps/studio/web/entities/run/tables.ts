// The results of runs as the tables of files (see csvText): the values of one,
// or of several side by side. The first row has the titles of the columns, with
// their units.
import type { CsvCell } from '@/shared/lib/csv';
import type { ComparedValue, TabledValue } from './values';

/** The values of a result, a row each. */
export function valuesTable(values: TabledValue[]): CsvCell[][] {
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
    ...values.map(({ name, title, radius, unit, value, error, limits, state }) => [
      name,
      title,
      radius,
      unit,
      value,
      error?.below ?? null,
      error?.above ?? null,
      limits?.min ?? null,
      limits?.max ?? null,
      state,
    ]),
  ];
}

/**
 * The values of several results side by side, a row each; names: of the results,
 * in the titles of their columns.
 */
export function comparedTable(rows: ComparedValue[], names: string[]): CsvCell[][] {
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
        value
          ? [value.value, value.error?.below ?? null, value.error?.above ?? null, value.state]
          : [null, null, null, null],
      ),
    ]),
  ];
}
