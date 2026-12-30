import { describe, expect, it } from 'vitest';
import type { DatasetDraft } from './draft';
import { EMPTY_ITEM } from './item';
import { NO_EDITS } from './prepEdits';
import { draftProblems } from './problems';
import { footprintOf, isReading } from './resolved';
import { NO_SPECTRAL } from './spectralAxis';
import { array, known, resolvedDraft } from './testDraft';

describe('the array of a file of several', () => {
  const muse = {
    'muse.fits': [
      array(1, 'DATA', [8, 7, 6]),
      array(2, 'STAT', [8, 7, 6]),
      array(3, 'DQ', [8, 7, 6]),
    ],
    'mask.fits': [array(0, 'PRIMARY', [8, 7, 6])],
  };
  const cube = (files: DatasetDraft['items'][string]['files']) =>
    resolvedDraft(
      'cube',
      { items: { cube: { ...EMPTY_ITEM, files } }, spectral: NO_SPECTRAL, edits: NO_EDITS },
      muse,
    );

  it('is never guessed for the errors and the mask', () => {
    const data = { file: 'muse.fits' };
    const resolved = cube({ data, error: data, mask: data });
    expect(resolved.arrays.cube.found).toMatchObject({
      data: { name: 'DATA' },
      error: undefined,
      mask: undefined,
    });
    expect(draftProblems(resolved)).toEqual([
      { severity: 'error', path: ['cube', 'error'], message: 'errors array not chosen' },
      { severity: 'error', path: ['cube', 'mask'], message: 'mask array not chosen' },
    ]);
    // An array counts as found if it was chosen or is the only one of its file
    const chosen = cube({ data, error: { ...data, array: 'STAT' }, mask: { file: 'mask.fits' } });
    expect(chosen.arrays.cube.found).toMatchObject({
      error: { name: 'STAT' },
      mask: { name: 'PRIMARY' },
    });
  });

  it('is never guessed for the footprint', () => {
    const footprint = footprintOf({ file: 'muse.fits' }, known(muse));
    expect(footprint.found).toBeUndefined();
    const resolved = { ...cube({ data: { file: 'muse.fits' } }), footprint };
    resolved.draft.footprint = { file: 'muse.fits' };
    expect(isReading(resolved)).toBe(false);
    expect(draftProblems(resolved)).toEqual([
      { severity: 'error', path: ['footprint'], message: 'footprint array not chosen' },
    ]);
  });
});
