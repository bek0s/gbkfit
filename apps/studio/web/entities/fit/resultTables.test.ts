// The tables that the results of fits are saved as.
import { expect, test } from 'vitest';
import { comparedTable, curvesTable, valuesTable } from './resultTables';
import { comparedValues, type ResultValue } from './resultValues';

const vt: ResultValue = {
  element: 'vt[1]',
  param: 'vt',
  title: 'Rotation speed',
  radius: 10,
  unit: 'km s-1',
  period: null,
  value: 120,
  below: 2,
  above: 3,
  min: 0,
  max: 200,
  limit: null,
  state: 'free',
};
const incl: ResultValue = {
  element: 'incl',
  param: 'incl',
  title: null,
  radius: null,
  unit: 'deg',
  period: null,
  value: 55,
  below: null,
  above: null,
  min: null,
  max: null,
  limit: null,
  state: 'fixed',
};

test('the values of a result are a row each', () => {
  const [titles, ...rows] = valuesTable([vt, incl]);
  expect(titles).toHaveLength(rows[0].length);
  expect(rows).toEqual([
    ['vt[1]', 'Rotation speed', 10, 'km s-1', 120, 2, 3, 0, 200, 'free'],
    ['incl', null, null, 'deg', 55, null, null, null, null, 'fixed'],
  ]);
});

test('those of several results are side by side, blank where one has none', () => {
  const rows = comparedValues([[vt, incl], [{ ...incl, value: 60 }]]);
  expect(comparedTable(rows, ['a-run1', 'b-run2'])).toEqual([
    [
      'name',
      'title',
      'radius (arcsec)',
      'unit',
      'a-run1 value',
      'a-run1 lower error',
      'a-run1 upper error',
      'a-run1 state',
      'b-run2 value',
      'b-run2 lower error',
      'b-run2 upper error',
      'b-run2 state',
    ],
    ['vt', 'Rotation speed', 10, 'km s-1', 120, 2, 3, 'free', null, null, null, null],
    ['incl', null, null, 'deg', 55, null, null, 'fixed', 60, null, null, 'fixed'],
  ]);
});

test('curves have the ends of their bands, and radii of their own', () => {
  const rotation = {
    name: 'rotation',
    label: '',
    colour: '',
    values: [50, null],
    band: { low: [40, null], high: [60, null] },
  };
  const inner = { name: 'inner', label: '', colour: '', values: [7], radius: [0.5] };
  expect(curvesTable([{ curves: [rotation, inner], unit: 'km/s' }], [1, 2])).toEqual([
    [
      'radius (arcsec)',
      'rotation (km/s)',
      'rotation low (km/s)',
      'rotation high (km/s)',
      'inner radius (arcsec)',
      'inner (km/s)',
    ],
    [1, 50, 40, 60, 0.5, 7],
    [2, null, null, null, null, null],
  ]);
  expect(curvesTable([{ curves: [inner], unit: '' }], [0.5])).toEqual([
    ['radius (arcsec)', 'inner'],
    [0.5, 7],
  ]);
});
