// The tables in which the results of runs are saved.
import { expect, test } from 'vitest';
import { comparedTable, valuesTable } from './tables';
import { resultValue } from './testValues';
import { comparedValues } from './values';

const vt = resultValue('vt[1]', 120, {
  title: 'Rotation speed',
  radius: 10,
  unit: 'km s-1',
  error: { below: 2, above: 3 },
  limits: { min: 0, max: 200 },
});
const incl = resultValue('incl', 55, { unit: 'deg', state: 'fixed' });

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
