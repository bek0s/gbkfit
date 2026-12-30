import { describe, expect, it } from 'vitest';
import type { DatasetDraft } from './draft';
import { EMPTY_ITEM } from './item';
import { datasetOptions } from './options';
import { prepRequest } from './preparation';
import { NO_EDITS } from './prepEdits';
import { draftProblems, headerProblems } from './problems';
import { NO_SPECTRAL } from './spectralAxis';
import { array, resolvedDraft } from './testDraft';

describe('a map that nothing is given of', () => {
  const files = { 'p/v.fits': [array(0, 'PRIMARY', [40, 30])] };
  const draft = (moment1: DatasetDraft['items'][string]): DatasetDraft => ({
    items: { moment0: EMPTY_ITEM, moment1 },
    spectral: NO_SPECTRAL,
    edits: NO_EDITS,
  });
  it('is left out once another has something', () => {
    const resolved = resolvedDraft(
      'moments',
      draft({ ...EMPTY_ITEM, files: { data: { file: 'p/v.fits' } } }),
      files,
    );
    expect(draftProblems(resolved)).toEqual([]);
    expect(datasetOptions(resolved, 'p')).toEqual({
      type: 'pixel_moments',
      moment1: { data: { file: 'v.fits', hdu: 'PRIMARY' } },
    });
    expect(prepRequest(resolved).options).toMatchObject({ file_d: ['p/v.fits'] });
  });
  it('is one problem of them all while none has', () => {
    expect(draftProblems(resolvedDraft('moments', draft(EMPTY_ITEM), files))).toEqual([
      { severity: 'error', path: ['files'], message: 'no map has data' },
    ]);
  });
  it('needs its data once it has anything else', () => {
    expect(
      draftProblems(resolvedDraft('moments', draft({ ...EMPTY_ITEM, errorValue: '2' }), files)),
    ).toEqual([{ severity: 'error', path: ['moment1', 'data'], message: 'missing' }]);
  });
});

describe('the spectral axis of a cube', () => {
  const draft = (line: string): DatasetDraft => ({
    items: { cube: { ...EMPTY_ITEM, files: { data: { file: 'ifu.fits' } } } },
    spectral: { ...NO_SPECTRAL, line, unit: 'Angstrom' },
    edits: NO_EDITS,
  });
  const ifu = { 'ifu.fits': [array(1, 'DATA', [80, 70, 240], ['RA---TAN', 'DEC--TAN', 'AWAV'])] };

  // The library reports the problem at the option that fixes it
  const restMissing = {
    severity: 'error' as const,
    path: ['spectral', 'rest'],
    message: 'AWAV axis: rest missing',
  };
  const missing = { 'ifu.fits': [{ ...ifu['ifu.fits'][0], problems: [restMissing] }] };
  const other = { severity: 'error' as const, path: ['unit'], message: "BUNIT 'JY/BEAM' invalid" };
  const unit = { 'ifu.fits': [{ ...ifu['ifu.fits'][0], problems: [other] }] };

  it('has the problems the library finds of the files, under their item', () => {
    expect(draftProblems(resolvedDraft('cube', draft(''), missing))).toEqual([
      { ...restMissing, path: ['cube', 'spectral', 'rest'] },
    ]);
    expect(draftProblems(resolvedDraft('cube', draft(''), unit))).toEqual([
      { ...other, path: ['cube', 'unit'] },
    ]);
    // The library has found no problem, and the draft has none of its own
    expect(draftProblems(resolvedDraft('cube', draft('6562.8'), ifu))).toEqual([]);
  });

  it('judges the problems of a header once it is of what is given', () => {
    // The line was typed, but the header has not been read again, so its problems are ignored
    expect(headerProblems(resolvedDraft('cube', draft('6562.8'), missing, ['ifu.fits']))).toEqual(
      {},
    );
    expect(draftProblems(resolvedDraft('cube', draft('6562.8'), missing, ['ifu.fits']))).toEqual(
      [],
    );
    // The header has been read for the typed line, so its problems count
    expect(headerProblems(resolvedDraft('cube', draft('6562.8'), unit))).toEqual({ cube: [other] });
  });
});
