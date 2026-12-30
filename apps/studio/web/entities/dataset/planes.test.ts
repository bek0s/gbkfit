import { describe, expect, it } from 'vitest';
import type { DatasetDraft } from './draft';
import { EMPTY_ITEM } from './item';
import { fileArray, withPlane } from './itemFiles';
import { datasetOptions, draftOfDataset } from './options';
import { prepRequest } from './preparation';
import { NO_EDITS } from './prepEdits';
import { draftProblems } from './problems';
import { NO_SPECTRAL } from './spectralAxis';
import { array, KIND, resolvedDraft } from './testDraft';

describe('the plane of an array of several images', () => {
  const lines = { planes: ['OII-3727', 'Hb-4862', 'Ha-6564'] };
  const maps = {
    'maps.fits': [
      { ...array(1, 'GVEL', [8, 7]), ...lines },
      { ...array(2, 'GVEL_IVAR', [8, 7]), ...lines, error_kind: 'inverse_variance' as const },
      { ...array(3, 'GVEL_MASK', [8, 7]), ...lines, mask_kind: 'invalid' as const },
      { ...array(4, 'SPECINDEX', [8, 7]), planes: ['D4000', 'Fe'] },
      array(5, 'SNR', [8, 7]),
    ],
  };
  const [velocity, ivar, , index] = maps['maps.fits'];
  const of = (plane?: number) => (name: string) => ({
    file: 'maps.fits',
    array: name,
    ...(plane === undefined ? {} : { plane }),
  });
  const files = (plane?: number) => ({
    data: of(plane)('GVEL'),
    error: of(plane)('GVEL_IVAR'),
    mask: of(plane)('GVEL_MASK'),
  });
  const draft = (chosen: DatasetDraft['items'][string]['files']): DatasetDraft => ({
    items: { moment1: { ...EMPTY_ITEM, files: chosen } },
    spectral: NO_SPECTRAL,
    edits: NO_EDITS,
  });
  const moments = (chosen: DatasetDraft['items'][string]['files']) =>
    resolvedDraft('moments', draft(chosen), maps);

  it('is asked for, of the data, their errors and their mask', () => {
    expect(draftProblems(moments(files()))).toEqual([
      {
        severity: 'error',
        path: ['moment1', 'data', 'plane'],
        message: 'plane not chosen · one of 3',
      },
      {
        severity: 'error',
        path: ['moment1', 'error', 'plane'],
        message: 'errors plane not chosen',
      },
      { severity: 'error', path: ['moment1', 'mask', 'plane'], message: 'mask plane not chosen' },
    ]);
    expect(draftProblems(moments(files(2)))).toEqual([]);
    // An array with one image has no plane to choose
    expect(moments({ data: { file: 'maps.fits' } }).arrays.moment1.found.data?.name).toBe('SNR');
    expect(draftProblems(moments({ data: { file: 'maps.fits' } }))).toEqual([]);
  });

  it('is in the options of the dataset, and in those of prep, and read again of them', () => {
    const resolved = moments(files(2));
    const map = (hdu: string) => ({ file: 'maps.fits', hdu, plane: 2 });
    const options = datasetOptions(resolved, '.');
    expect(options).toMatchObject({
      moment1: { data: map('GVEL'), error: map('GVEL_IVAR'), mask: map('GVEL_MASK') },
    });
    expect(draftOfDataset(KIND.moments, options, '.').items.moment1.files).toEqual(files(2));
    expect(prepRequest(resolved).options).toMatchObject({
      file_d: [map('GVEL')],
      file_e: [map('GVEL_IVAR')],
      file_m: [map('GVEL_MASK')],
    });
  });

  it('of the errors starts at that of the data, of the same images', () => {
    const like = { array: velocity, plane: 2 };
    expect(fileArray('maps.fits', maps['maps.fits'], ivar, like)).toEqual(of(2)('GVEL_IVAR'));
    expect(fileArray('maps.fits', maps['maps.fits'], index, like)).toEqual(of()('SPECINDEX'));
  });

  it('of the data takes the errors and the mask with it, unless they are on another', () => {
    const chosen = (
      now: DatasetDraft['items'][string]['files'],
      role: 'data' | 'error',
      plane: number,
    ) => withPlane(draft(now).items.moment1, moments(now).arrays.moment1, role, plane).files;
    expect(chosen(files(), 'data', 2)).toEqual(files(2));
    expect(chosen(files(2), 'data', 1)).toEqual(files(1));
    const apart = { ...files(2), error: of(0)('GVEL_IVAR') };
    expect(chosen(files(2), 'error', 0)).toEqual(apart);
    expect(chosen(apart, 'data', 1)).toEqual({ ...files(1), error: of(0)('GVEL_IVAR') });
  });
});
