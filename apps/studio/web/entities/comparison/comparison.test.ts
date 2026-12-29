import { expect, test } from 'vitest';
import { shortTitles } from './comparison';

const titles = (...runs: [string, number][]) =>
  shortTitles(runs.map(([setup, number]) => ({ setup, number })));

test('runs of one fit are called by their numbers, one alone by its fit too', () => {
  expect(titles(['disk', 1], ['disk', 3])).toEqual(['run 1', 'run 3']);
  expect(titles(['disk', 1])).toEqual(['disk, run 1']);
});

test('the names of several fits go without the words that all begin with', () => {
  expect(titles(['ngc_kin', 2], ['ngc_free-light', 1])).toEqual([
    'kin, run 2',
    'free-light, run 1',
  ]);
  expect(titles(['ngc', 1], ['ngc_kin', 1])).toEqual(['ngc, run 1', 'ngc_kin, run 1']);
  expect(titles(['disk', 1], ['ring', 1])).toEqual(['disk, run 1', 'ring, run 1']);
});
