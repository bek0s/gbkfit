import { expect, test } from 'vitest';
import type { AnyRun } from '@/shared/api/contract';
import { meritsOf } from './merits';

// A run of a fit with a result, of its number, its χ²ᵣ and what else is of it
const run = (number: number, chi2: number, other: object = {}) =>
  ({
    number,
    state: 'complete',
    data_revision: 'a',
    warnings: [],
    statistics: { reduced_chi2: chi2, bic: 10 * chi2, npoints: 100 },
    ...other,
  }) as unknown as AnyRun;
const lowestOf = (...runs: AnyRun[]) => meritsOf(runs).lowest.reduced_chi2?.run.number;
const NOT_CONVERGED = { warnings: [{ kind: 'not_converged', message: '' }] };

test('the lowest is of the runs that fit the data of the latest as it did', () => {
  expect(lowestOf(run(1, 1), run(2, 3), run(3, 2))).toBe(1);
  expect(lowestOf(run(1, 1, { data_revision: 'b' }), run(2, 3), run(3, 2))).toBe(3);
  expect(lowestOf(run(1, 1, { data_revision: null }), run(2, 3, { data_revision: null }))).toBe(2);
  const fewer = { statistics: { reduced_chi2: 1, bic: 1, npoints: 50 } };
  expect(lowestOf(run(1, 1, fewer), run(2, 3))).toBe(2);
});

test('a run that did not converge is compared only if none did', () => {
  expect(lowestOf(run(1, 1, NOT_CONVERGED), run(2, 3))).toBe(2);
  expect(lowestOf(run(1, 1, NOT_CONVERGED), run(2, 3, NOT_CONVERGED))).toBe(1);
});

test('of equal ones it is the first, and runs without a result have none', () => {
  expect(lowestOf(run(1, 2), run(2, 2))).toBe(1);
  expect(lowestOf(run(1, 2), run(2, 0, { state: 'queued', statistics: null }))).toBe(1);
  expect(meritsOf([])).toEqual({ last: null, lowest: { reduced_chi2: null, bic: null } });
});
