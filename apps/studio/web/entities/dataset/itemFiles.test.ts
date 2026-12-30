import { expect, test } from 'vitest';
import { type DatasetItem, EMPTY_ITEM } from './item';
import { withErrorValue, withFile } from './itemFiles';

const item: DatasetItem = {
  files: { data: { file: 'cube.fits' }, error: { file: 'noise.fits' } },
  errorValue: null,
  errorKind: 'variance',
  maskKind: 'invalid',
  unit: 'Jy',
};

test('what is said of a file goes with it', () => {
  const next = withFile(item, 'data', { file: 'other.fits' });
  expect(next).toEqual({
    ...item,
    files: { data: { file: 'other.fits' }, error: { file: 'noise.fits' } },
    unit: '',
  });
});

test('a file removed is no longer among the files', () => {
  const next = withFile(item, 'error', undefined);
  expect(next.files).toEqual({ data: { file: 'cube.fits' } });
  expect(next.errorKind).toBeNull();
  expect(withFile(EMPTY_ITEM, 'mask', undefined)).toEqual(EMPTY_ITEM);
});

test('one value of errors and their file replace each other', () => {
  const valued = withErrorValue(item, '0.1');
  expect(valued).toMatchObject({ files: { data: { file: 'cube.fits' } }, errorValue: '0.1' });
  expect(withFile(valued, 'error', { file: 'noise.fits' }).errorValue).toBeNull();
});
