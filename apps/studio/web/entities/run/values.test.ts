// The values of results of runs as rows: those so far, and those of several
// results side by side.
import { expect, test } from 'vitest';
import { resultValue } from './testValues';
import { apart, comparedValues, freeValues, valuesSoFar } from './values';

// The rotation speed of each ring at these radii, and an angle that is fixed
const resultOf = (speeds: number[], radii: number[] | null, unit = 'km s-1') => [
  ...speeds.map((speed, i) =>
    resultValue(`vt[${i}]`, speed, { title: 'Speed', radius: radii?.[i] ?? null, unit }),
  ),
  resultValue('incl', 55, { state: 'fixed' }),
];

test('the values so far are of what a run fits', () => {
  const elements = [
    resultValue('posa', 0, { state: 'fixed' }),
    resultValue('incl', 0, { title: 'Inclination', start: 30 }),
  ];
  expect(valuesSoFar(elements, { incl: 40 })).toEqual([
    resultValue('incl', 40, { title: 'Inclination' }),
  ]);
});

test('values are apart by more than their errors, angles the short way round', () => {
  const at = (angle: number, period: number | null = 360) =>
    resultValue('posa', angle, { period, error: { below: 2, above: 2 } });
  expect(apart(at(100), at(102))).toBe(false);
  expect(apart(at(100), at(103))).toBe(true);
  expect(apart(at(359), at(1))).toBe(false);
  expect(apart(at(1), at(355))).toBe(true);
  expect(apart(at(359, null), at(1, null))).toBe(true);
  expect(apart(at(100), { ...at(200), error: null })).toBe(false);
});

test('the rings of results are side by side by their radii', () => {
  const rows = comparedValues([
    resultOf([80, 120, 130], [5, 10, 15]),
    resultOf([81, 131], [5, 15]),
  ]);
  expect(
    rows.map((row) => [row.name, row.radius, ...row.values.map((value) => value?.value ?? null)]),
  ).toEqual([
    ['vt', 5, 80, 81],
    ['vt', 10, 120, null],
    ['vt', 15, 130, 131],
    ['incl', null, 55, 55],
  ]);
});

test('values in other units are not of the same row', () => {
  const rows = comparedValues([resultOf([80], null), resultOf([80], null, 'm s-1')]);
  expect(rows.filter((row) => row.name === 'vt[0]').map((row) => row.unit)).toEqual([
    'km s-1',
    'm s-1',
  ]);
});

test('the free values of a result are named by title, and by what makes them if titles repeat', () => {
  const [inner, outer, incl] = resultOf([90, 100], [2, 4]);
  const angle = (name: string) => resultValue(name, 0, { title: 'Position angle' });
  const [posa, lens] = [angle('posa'), angle('lens_posa')];
  const free = freeValues(
    [inner, outer, incl, posa, lens],
    [
      { title: 'disk', params: [inner, outer, incl, posa] },
      { title: 'lens', params: [lens] },
    ],
  );
  expect(free.map(({ name, label }) => [name, label])).toEqual([
    ['vt[0]', 'Speed at 2″'],
    ['vt[1]', 'Speed at 4″'],
    ['posa', 'Position angle, disk'],
    ['lens_posa', 'Position angle, lens'],
  ]);
});
