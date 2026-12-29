import { expect, test } from 'vitest';
import type { AnyRun } from '@/shared/api/contract';
import { bicBehind, rankedByBic } from './merits';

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
