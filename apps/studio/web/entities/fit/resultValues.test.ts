// The values of results of fits as rows: what is said of each, and those
// of several results side by side.
import { expect, test } from 'vitest';
import type { FitResult } from './result';
import {
  apart,
  comparedValues,
  freeValues,
  valuesOf,
  type ParamFacts,
  type ResultValue,
} from './resultValues';

// A result of a rotation speed for each ring, a tied and a fixed value
function resultOf(vt: number[], units: Record<string, string> = { vt: 'km s-1' }): FitResult {
  const free = Object.fromEntries(vt.map((value, i) => [`vt[${i}]`, value]));
  return {
    params: { properties: { vt: { min: 0, max: 200 }, incl: 55, posa: '2 * incl' } },
    units,
    nevals: 10,
    time: 1,
    success: true,
    message: '',
    warnings: [{ kind: 'limits', message: 'at a limit: vt[1] (max)', elements: ['vt[1]'] }],
    evidence: null,
    posterior: null,
    bootstrap: null,
    solutions: [
      {
        free,
        elements: { ...free, incl: 55, posa: 110 },
        chi2: 1,
        nresiduals: 1,
        nfitted: 1,
        reduced_chi2: 1,
        aic: 1,
        bic: 1,
        covariance: { std: Object.fromEntries(vt.map((_, i) => [`vt[${i}]`, 2])) },
      },
    ],
  };
}

function ringsAt(radii: number[]): Map<string, ParamFacts> {
  return new Map([['vt', { title: 'Rotation speed', group: 'disk', radii }]]);
}

test('the values of a result say their ring, errors, range and what set them', () => {
  const [inner, outer, incl, posa] = valuesOf(resultOf([80, 200]), ringsAt([5, 10]));
  expect(inner).toMatchObject({
    element: 'vt[0]',
    param: 'vt',
    title: 'Rotation speed',
    radius: 5,
    unit: 'km s-1',
    value: 80,
    below: 2,
    above: 2,
    min: 0,
    max: 200,
    limit: null,
    state: 'free',
  });
  expect(outer).toMatchObject({ radius: 10, value: 200, limit: 'max' });
  expect(incl).toMatchObject({
    title: null,
    radius: null,
    unit: null,
    value: 55,
    below: null,
    min: null,
    state: 'fixed',
  });
  expect(posa.state).toBe('tied');
});

test('values are apart by more than their errors, angles the short way round', () => {
  const [value] = valuesOf(resultOf([80]), new Map());
  const at = (angle: number, period: number | null = 360) => ({ ...value, value: angle, period });
  expect(apart(at(100), at(102))).toBe(false);
  expect(apart(at(100), at(103))).toBe(true);
  expect(apart(at(359), at(1))).toBe(false);
  expect(apart(at(1), at(355))).toBe(true);
  expect(apart(at(359, null), at(1, null))).toBe(true);
  expect(apart(at(100), { ...at(200), below: null })).toBe(false);
});

test('the rings of results are side by side by their radii', () => {
  const rows = comparedValues([
    valuesOf(resultOf([80, 120, 130]), ringsAt([5, 10, 15])),
    valuesOf(resultOf([81, 131]), ringsAt([5, 15])),
  ]);
  expect(
    rows.map((row) => [row.name, row.radius, ...row.values.map((value) => value?.value ?? null)]),
  ).toEqual([
    ['vt', 5, 80, 81],
    ['vt', 10, 120, null],
    ['vt', 15, 130, 131],
    ['incl', null, 55, 55],
    ['posa', null, 110, 110],
  ]);
});

test('values in other units are not of the same row', () => {
  const rows = comparedValues([
    valuesOf(resultOf([80]), new Map()),
    valuesOf(resultOf([80], { vt: 'm s-1' }), new Map()),
  ]);
  expect(rows.filter((row) => row.name === 'vt[0]').map((row) => row.unit)).toEqual([
    'km s-1',
    'm s-1',
  ]);
});

test('the free values of a result are named by title, and by what makes them if titles repeat', () => {
  const groups = [
    { title: 'disk', params: [{ name: 'vt' }, { name: 'posa' }] },
    { title: 'lens', params: [{ name: 'lens_posa' }] },
  ];
  const angle = (param: string): ResultValue => ({
    element: param,
    param,
    title: 'Position angle',
    radius: null,
    unit: 'deg',
    period: 360,
    value: 0,
    below: null,
    above: null,
    min: null,
    max: null,
    limit: null,
    state: 'free',
  });
  const free = freeValues(
    [...valuesOf(resultOf([90, 100]), ringsAt([2, 4])), angle('posa'), angle('lens_posa')],
    groups,
  );
  expect(free.map(({ element, label }) => [element, label])).toEqual([
    ['vt[0]', 'Rotation speed at 2″'],
    ['vt[1]', 'Rotation speed at 4″'],
    ['posa', 'Position angle, disk'],
    ['lens_posa', 'Position angle, lens'],
  ]);
});
