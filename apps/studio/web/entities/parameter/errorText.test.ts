import { expect, test } from 'vitest';
import { ApiError } from '@/shared/api/client';
import type { Problem } from '@/shared/api/contract';
import { errorText, valueProblems } from './errorText';

const PARAMS = [
  { name: 'disk_ypos', title: 'Centre (y)' },
  { name: 'disk_posa', title: 'Position angle' },
  { name: 'gas_posa', title: 'Position angle' },
  { name: 'own', title: null },
];

const refused = (...problems: [path: Problem['path'], message: string][]) =>
  new ApiError({
    type: 'invalid',
    title: 'Invalid',
    status: 422,
    detail: 'as the server says it',
    problems: problems.map(([path, message]) => ({ severity: 'error', path, message })),
  });

test('a parameter is called as its field is', () => {
  const galaxy = refused([['properties', 'disk_ypos'], "unknown name 'abc'"]);
  expect(errorText(galaxy, PARAMS)).toBe("Centre (y): unknown name 'abc'");
  const fit = refused([['params', 0, 'properties', 'disk_ypos', 'value'], 'must be a number']);
  expect(errorText(fit, PARAMS)).toBe('Centre (y): must be a number');
});

test('one whose title others have is called by its name too', () => {
  const both = refused(
    [['properties', 'gas_posa[0:3]'], 'no value'],
    [['properties', 'own'], 'no value'],
  );
  expect(errorText(both, PARAMS)).toBe('Position angle, gas_posa: no value; own: no value');
});

test('what is of no parameter known is said as the server says it', () => {
  expect(errorText(refused(), PARAMS)).toBe('as the server says it');
  expect(errorText(refused([['properties', 'other'], 'no']), PARAMS)).toBe('as the server says it');
  expect(errorText(refused([['components', 0], 'no']), PARAMS)).toBe('as the server says it');
  expect(errorText(new Error('no answer'), PARAMS)).toBe('no answer');
});

test('the problems of values have the paths of their rows', () => {
  const error = refused(
    [['properties', 'gas_posa[0:3]'], 'no value'],
    [['components', 0, 'rmax'], 'too small'],
  );
  const owned = [{ name: 'gas_posa', owner: ['components', 1] }];
  const path = ['components', 1, 'properties', 'gas_posa'];
  expect(valueProblems(error, owned)).toEqual([{ severity: 'error', path, message: 'no value' }]);
  expect(valueProblems(new Error('no answer'), owned)).toEqual([]);
  expect(valueProblems(null, owned)).toEqual([]);
});

test('the problem of a value without a parameter keeps its path', () => {
  const path = ['properties', 'other'];
  expect(valueProblems(refused([path, 'no']), [])).toEqual([
    { severity: 'error', path, message: 'no' },
  ]);
});
