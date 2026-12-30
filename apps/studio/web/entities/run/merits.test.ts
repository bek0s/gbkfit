import { expect, test } from 'vitest';
import type { AnyRun } from '@/shared/api/contract';
import { bicBehind, meritsOf, rankedByBic } from './merits';

// A run with a result, of its number, its BIC, and what else is of it
const run = (number: number, bic: number | null, other: object = {}) =>
  ({
    number,
    data_revision: 'a',
    statistics: { reduced_chi2: 1, bic, npoints: 100 },
    ...other,
  }) as unknown as AnyRun;
const numbersOf = (...runs: AnyRun[]) => rankedByBic(runs).map(({ run }) => run.number);

test('the results of the same data are ranked by their BIC', () => {
  expect(numbersOf(run(1, 30), run(2, 10), run(3, null), run(4, 20))).toEqual([2, 4, 1]);
  const queued = run(5, 0, { statistics: null });
  expect(numbersOf(queued, run(1, 30))).toEqual([1]);
  expect(numbersOf()).toEqual([]);
});

test('results of other data are not ranked, nor of other values of them, nor of unknown ones', () => {
  expect(numbersOf(run(1, 30), run(2, 10, { data_revision: 'b' }))).toEqual([]);
  const fewer = { statistics: { reduced_chi2: 1, bic: 5, npoints: 50 } };
  expect(numbersOf(run(1, 30), run(2, 0, fewer))).toEqual([]);
  const unknown = { data_revision: null };
  expect(numbersOf(run(1, 30, unknown), run(2, 10, unknown))).toEqual([]);
});

test('a result is behind the best of those that compare with it', () => {
  const [first, second, other] = [run(1, 30), run(2, 10), run(3, 0, { data_revision: 'b' })];
  const runs = [first, second, other];
  expect(runs.map((one) => bicBehind(one, runs))).toEqual([20, 0, null]);
});

// A run of a fit with a result, of its number, its χ²ᵣ and what else is of it
const fitted = (number: number, chi2: number, other: object = {}) =>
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
  expect(lowestOf(fitted(1, 1), fitted(2, 3), fitted(3, 2))).toBe(1);
  expect(lowestOf(fitted(1, 1, { data_revision: 'b' }), fitted(2, 3), fitted(3, 2))).toBe(3);
  expect(
    lowestOf(fitted(1, 1, { data_revision: null }), fitted(2, 3, { data_revision: null })),
  ).toBe(2);
  const fewer = { statistics: { reduced_chi2: 1, bic: 1, npoints: 50 } };
  expect(lowestOf(fitted(1, 1, fewer), fitted(2, 3))).toBe(2);
});

test('a run that did not converge is compared only if none did', () => {
  expect(lowestOf(fitted(1, 1, NOT_CONVERGED), fitted(2, 3))).toBe(2);
  expect(lowestOf(fitted(1, 1, NOT_CONVERGED), fitted(2, 3, NOT_CONVERGED))).toBe(1);
});

test('of equal ones it is the first, and runs without a result have none', () => {
  expect(lowestOf(fitted(1, 2), fitted(2, 2))).toBe(1);
  expect(lowestOf(fitted(1, 2), fitted(2, 0, { state: 'queued', statistics: null }))).toBe(1);
  expect(meritsOf([])).toEqual({
    last: null,
    compared: [],
    lowest: { reduced_chi2: null, bic: null },
  });
});
