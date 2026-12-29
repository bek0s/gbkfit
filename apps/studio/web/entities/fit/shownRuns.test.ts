// Which runs of a fit its row shows.
import { expect, test } from 'vitest';
import { shownRuns, type RunFit } from './shownRuns';

const run = (key: string, value: number | null, converged = true): RunFit => ({
  key,
  value,
  chi2: value === null ? null : value.toFixed(2),
  converged,
});

test('the newest, and the lowest', () => {
  const runs = [run('1', 2), run('2', 1), run('3', 3), run('4', 4), run('5', null)];
  expect(shownRuns(runs, 3, null, null)).toEqual({
    shown: ['5', '4', '2'],
    lowest: '2',
    isLowestSaid: true,
  });
  expect(shownRuns(runs, 5, null, null).shown).toEqual(['5', '4', '3', '2', '1']);
});

test('the lowest is of those that converged, if any did', () => {
  expect(shownRuns([run('1', 1, false), run('2', 2), run('3', 3)], 3, null, null).lowest).toBe('2');
  expect(shownRuns([run('1', 1, false), run('2', 2, false)], 3, null, null).lowest).toBe('1');
});

test('runs alike have no lowest', () => {
  expect(shownRuns([run('1', 6.499), run('2', 6.4991)], 1, null, null)).toEqual({
    shown: ['2'],
    lowest: '1',
    isLowestSaid: false,
  });
});

test('one that was chosen stays beside them', () => {
  const runs = ['1', '2', '3', '4'].map((key) => run(key, null));
  expect(shownRuns(runs, 2, '1', null).shown).toEqual(['4', '3', '1']);
  expect(shownRuns(runs, 2, '4', '1').shown).toEqual(['4', '3', '1']);
  expect(shownRuns(runs, 2, '2', '1').shown).toEqual(['4', '3', '2']);
});
