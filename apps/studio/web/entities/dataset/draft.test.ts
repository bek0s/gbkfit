import { expect, test } from 'vitest';
import { newDraft, withItem, withItemEdited, withoutDatasetItem, type DatasetDraft } from './draft';
import { EMPTY_ITEM } from './item';
import { NO_EDITS } from './prepEdits';
import { NO_SPECTRAL } from './spectralAxis';

const item = { ...EMPTY_ITEM, files: { data: { file: 'cube.fits', array: 0 } } };
const draft: DatasetDraft = {
  items: { cube: item },
  spectral: { ...NO_SPECTRAL, convention: 'radio' },
  edits: { ...NO_EDITS, x: ['2', '30'], noise: true },
  footprint: { file: 'footprint.fits' },
};

test('what is said of a file starts again with another', () => {
  const other = { ...item, files: { data: { file: 'other.fits' } } };
  const again = { items: { cube: other }, spectral: NO_SPECTRAL, edits: NO_EDITS };
  expect(withItem(draft, 'cube', other)).toEqual(again);
  expect(withoutDatasetItem(draft, 'cube')).toEqual({ ...again, items: {} });
  // The edits stay if another image of the same array is chosen, or if an item is added
  const plane = { ...item, files: { data: { file: 'cube.fits', array: 0, plane: 2 } } };
  expect(withItem(draft, 'cube', plane)).toEqual({ ...draft, items: { cube: plane } });
  expect(withItem(draft, 'more', EMPTY_ITEM).edits).toBe(draft.edits);
  expect(newDraft('cube').edits).toBe(NO_EDITS);
});

test('an item is edited as it is by then, and none that is gone', () => {
  const inUnit = withItemEdited(draft, 'cube', (now) => ({ ...now, unit: 'Jy/beam' }));
  const { items } = withItemEdited(inUnit, 'cube', (now) => ({ ...now, errorValue: '0.002' }));
  expect(items.cube).toEqual({ ...item, unit: 'Jy/beam', errorValue: '0.002' });
  expect(withItemEdited(draft, 'moment0', () => item)).toBe(draft);
});

test('errors given are instead of those that prep would make', () => {
  const edits = { ...draft.edits, noise: false };
  const file = { ...item, files: { ...item.files, error: { file: 'noise.fits' } } };
  expect(withItem(draft, 'cube', file).edits).toEqual(edits);
  const value = { ...item, errorValue: '0.002' };
  expect(withItem(draft, 'cube', value).edits).toEqual(edits);
  const added = { ...draft, edits: { ...edits, added: '0.1', seed: '3' } };
  expect(withItem(added, 'cube', value).edits).toEqual(edits);
});
