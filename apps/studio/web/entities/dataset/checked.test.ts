import { describe, expect, it } from 'vitest';
import type { DatasetCheck, DatasetFile } from '@/shared/api/contract';
import type { Problem } from '@/shared/lib/problems';
import { checkedDataset } from './checked';
import { draftOfDataset } from './options';
import { isReading } from './resolved';
import { array, KIND } from './testDraft';

const map = { file: 'data/map.fits', hdu: 0 };
const maps = draftOfDataset(
  KIND.moments,
  { type: 'pixel_moments', moment0: { data: map, mask: 'data/mask.fits' }, moment1: { data: map } },
  'study',
);
const found = (...option: string[]): DatasetFile => ({
  option,
  array: array(0, option.join('.'), [6, 5]),
  problem: null,
  is_prepared: option[0] === 'moment0',
});
const warning: Problem = {
  severity: 'warning',
  path: ['moment1', 'error'],
  message: 'none given',
};
const check: DatasetCheck = {
  dataset: 'maps',
  files: [found('moment0', 'data'), found('moment0', 'mask'), found('moment1', 'data')],
  problems: [warning],
};

describe('a dataset of a list', () => {
  it('has the arrays that its check found, each of its option', () => {
    const dataset = checkedDataset(KIND.moments, maps, check);
    expect(isReading(dataset)).toBe(false);
    expect(dataset.arrays.moment0.found).toMatchObject({
      data: { name: 'moment0.data' },
      mask: { name: 'moment0.mask' },
    });
    expect(dataset.arrays.moment1.found.data?.name).toBe('moment1.data');
    expect(dataset.isPrepared).toBe(true);
    expect(dataset.problems).toEqual([warning]);
  });

  it('is being read until its check comes', () => {
    const dataset = checkedDataset(KIND.moments, maps, undefined);
    expect(isReading(dataset)).toBe(true);
    expect(dataset.problems).toEqual([]);
    expect(dataset.isPrepared).toBeUndefined();
  });

  it('says why a file of it cannot be read', () => {
    const [data, mask, ...others] = check.files;
    const unreadable = { ...mask, array: null, problem: 'no such file' };
    const dataset = checkedDataset(KIND.moments, maps, {
      ...check,
      files: [data, unreadable, ...others],
    });
    expect(dataset.problems).toEqual([
      { severity: 'error', path: ['moment0', 'mask'], message: 'mask unreadable · no such file' },
      warning,
    ]);
  });

  it('has the options of a cube as those of its one item', () => {
    const cube = draftOfDataset(KIND.cube, { data: 'cube.fits', footprint: 'seen.fits' }, 'study');
    const dataset = checkedDataset(KIND.cube, cube, {
      dataset: 'cube',
      files: [
        { ...found('data'), array: array(0, 'CUBE', [6, 5, 4]) },
        { ...found('footprint'), array: array(0, 'SEEN', [6, 5]) },
      ],
      problems: [{ ...warning, path: ['error'] }],
    });
    expect(dataset.arrays.cube.found.data?.name).toBe('CUBE');
    expect(dataset.footprint.found?.name).toBe('SEEN');
    expect(dataset.problems).toEqual([{ ...warning, path: ['cube', 'error'] }]);
  });
});
