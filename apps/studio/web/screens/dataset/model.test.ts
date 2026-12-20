// The round trip that editing a dataset rests on: the options of prep of
// a draft, recorded by the server, give back the draft (its files and its
// edits); and the problems of a draft.
import { describe, expect, it } from 'vitest';
import type { ArrayInfo } from '../../api/client';
import {
  arraysOf,
  catalogueLineOf,
  catalogueRests,
  draftOfPreparation,
  EMPTY_ITEM,
  headerProblems,
  NO_EDITS,
  NO_FOOTPRINT,
  NO_SPECTRAL,
  preparedOptions,
  prepRequest,
  problemsOf,
  savedAgain,
  siblings,
  type Draft,
  type Kind,
  type Resolved,
} from './model';

function array(index: number, name: string, shape: number[], axes = ['RA---TAN', 'DEC--TAN', 'VRAD']): ArrayInfo {
  return { index, name, shape, axes: axes.slice(0, shape.length), axis_units: axes.slice(0, shape.length).map(() => ''), unit: 'Jy/beam', step: null, beam: null, rms: null, ambiguous_velocity: false, problems: [] };
}

// (stale: the files described for other inputs, being read again)
function resolve(kind: Kind, draft: Draft, files: Record<string, ArrayInfo[]>, stale: string[] = []): Resolved {
  const describe = (path: string) => ({ arrays: files[path], current: !stale.includes(path) });
  const ndim = kind === 'cube' ? 3 : 2;
  const reading = { spectral: {}, dataUnit: null };
  return {
    kind,
    draft,
    arrays: Object.fromEntries(Object.entries(draft.items).map(([key, item]) => [key, arraysOf(item, describe, ndim)])),
    footprint: NO_FOOTPRINT,
    reading,
  };
}

describe('a draft prepared and edited again', () => {
  it('gives back the files and the edits of a cube', () => {
    // (of errors whose header says they are variances, as that of MUSE does)
    const files = { 'p/data/cube.fits': [array(0, 'PRIMARY', [40, 30, 20]), { ...array(1, 'STAT', [40, 30, 20]), holds: 'variance' as const }] };
    const draft: Draft = {
      items: { cube: { files: { data: { file: 'p/data/cube.fits' }, error: { file: 'p/data/cube.fits', array: 'STAT' } }, errorValue: null, errorKind: null, maskKind: 'valid', unit: '' } },
      spectral: { kind: null, convention: 'radio', line: '', unit: '', redshift: '', axisUnit: '', medium: 'air' },
      edits: { ...NO_EDITS, x: ['2', '30'], channels: ['5', '14'], values: { cube: { below: '0.001', above: '', sigma: '' } }, regions: '1', minify: true },
    };
    const request = prepRequest(resolve('cube', draft, files), 'p');
    expect(request.options).toMatchObject({ roi_spat: [2, 31, 0, 30], roi_spec: [5, 15], clip_min: 0.001, error_kind: 'variance', spectral: { convention: 'radio', medium: 'air' } });
    const prepared = { file_d: 'p/data/prep_cube.fits', file_e: 'p/data/prep_cube_error.fits' };
    const dataset = preparedOptions(resolve('cube', draft, files), prepared, 'p');
    const again = draftOfPreparation('cube', dataset, { ...request, files: prepared, time: '' }, 'p');
    expect(again.items.cube.files).toEqual({ data: { file: 'p/data/cube.fits', array: 'PRIMARY' }, error: { file: 'p/data/cube.fits', array: 'STAT' } });
    expect(again.items.cube.errorKind).toBe('variance');
    expect(again.spectral).toEqual(draft.spectral);
    expect(again.edits).toEqual({ ...draft.edits, y: ['0', '29'] });
    expect(again.spectral.convention).toBe('radio');
  });

  it('finds each moment map in the lists of prep', () => {
    const map = (name: string) => [array(0, name, [10, 8])];
    const files = { 'data/m0.fits': map('M0'), 'data/m1.fits': map('M1') };
    const draft: Draft = {
      items: { moment0: { ...EMPTY_ITEM, files: { data: { file: 'data/m0.fits' } } }, moment1: { ...EMPTY_ITEM, files: { data: { file: 'data/m1.fits' } } } },
      spectral: NO_SPECTRAL,
      edits: { ...NO_EDITS, values: { moment1: { below: '', above: '300', sigma: '' } } },
    };
    const request = prepRequest(resolve('moments', draft, files), '.');
    expect(request.options).toMatchObject({ file_d: ['data/m0.fits', 'data/m1.fits'], clip_max: [null, 300], clip_min: null });
    const prepared = { file_d: ['data/prep_m0.fits', 'data/prep_m1.fits'] };
    const dataset = preparedOptions(resolve('moments', draft, files), prepared, '.');
    expect(dataset).toEqual({ type: 'pixel_moments', moment0: { data: 'data/prep_m0.fits' }, moment1: { data: 'data/prep_m1.fits' } });
    const again = draftOfPreparation('moments', dataset, { ...request, files: prepared, time: '' }, '.');
    expect(again.items.moment1.files.data?.file).toBe('data/m1.fits');
    expect(again.edits.values.moment1.above).toBe('300');
  });
});

describe('the spectral axis of a cube', () => {
  const draft = (line: string): Draft => ({
    items: { cube: { ...EMPTY_ITEM, files: { data: { file: 'ifu.fits' } } } },
    spectral: { ...NO_SPECTRAL, line, unit: 'Angstrom' },
    edits: NO_EDITS,
  });
  const ifu = { 'ifu.fits': [array(1, 'DATA', [80, 70, 240], ['RA---TAN', 'DEC--TAN', 'AWAV'])] };

  // (the library's problem of the file, of the option that fixes it)
  const restMissing = { severity: 'error' as const, path: ['spectral', 'rest'], message: 'AWAV axis: rest missing' };
  const missing = { 'ifu.fits': [{ ...ifu['ifu.fits'][0], problems: [restMissing] }] };
  const other = { severity: 'error' as const, path: ['unit'], message: "BUNIT 'JY/BEAM' invalid" };
  const unit = { 'ifu.fits': [{ ...ifu['ifu.fits'][0], problems: [other] }] };

  it('has the problems the library finds of the files, under their item', () => {
    expect(problemsOf(resolve('cube', draft(''), missing))).toEqual([{ ...restMissing, path: ['cube', 'spectral', 'rest'] }]);
    expect(problemsOf(resolve('cube', draft(''), unit))).toEqual([{ ...other, path: ['cube', 'unit'] }]);
    // (none found: nothing of its own)
    expect(problemsOf(resolve('cube', draft('6562.8'), ifu))).toEqual([]);
  });

  it('judges the problems of a header once it is of what is given', () => {
    // (the line typed, the header read again for it: not judged yet)
    expect(headerProblems(resolve('cube', draft('6562.8'), missing, ['ifu.fits']))).toEqual({});
    expect(problemsOf(resolve('cube', draft('6562.8'), missing, ['ifu.fits']))).toEqual([]);
    // (read for it: its own)
    expect(headerProblems(resolve('cube', draft('6562.8'), unit))).toEqual({ cube: [other] });
  });
});

describe('the arrays offered for errors, a mask and a footprint', () => {
  // (of any shape: the library says if one cannot be read there)
  it('are the others of the file of the data, in its order', () => {
    const files = { 'muse.fits': [array(1, 'DATA', [8, 7, 6]), array(2, 'STAT', [8, 7, 6]), array(3, 'DQ', [8, 7, 6]), array(4, 'SMALL', [8, 7])] };
    const resolved = resolve('cube', { items: { cube: { ...EMPTY_ITEM, files: { data: { file: 'muse.fits' } } } }, spectral: NO_SPECTRAL, edits: NO_EDITS }, files);
    expect(siblings(resolved.arrays.cube).map((a) => a.name)).toEqual(['STAT', 'DQ', 'SMALL']);
  });
});

describe('the lines of the catalogue', () => {
  const catalogue = [
    { name: 'halpha', rest: '6564.61 Angstrom', wavelength: 6564.61e-10, air: 6562.797294e-10, frequency: null },
    { name: 'hi21', rest: '1.420406 GHz', wavelength: null, air: null, frequency: 1420405751.768 },
  ];

  it('are those of the axis, in its medium and unit', () => {
    expect(catalogueRests(catalogue, 'wave', 'air', 'Angstrom')).toEqual([{ name: 'halpha', rest: '6562.7973' }]);
    expect(catalogueRests(catalogue, 'wave', 'vacuum', 'nm')).toEqual([{ name: 'halpha', rest: '656.461' }]);
    expect(catalogueRests(catalogue, 'freq', null, 'MHz')).toEqual([{ name: 'hi21', rest: '1420.4058' }]);
    expect(catalogueRests(catalogue, 'wave', 'air', 'MHz')).toEqual([]);
  });

  it('name a typed rest that is one of theirs', () => {
    const rests = catalogueRests(catalogue, 'wave', 'air', 'Angstrom');
    expect(catalogueLineOf(rests, '6562.7973')).toBe('halpha');
    expect(catalogueLineOf(rests, '6562.8')).toBeNull();
    expect(catalogueLineOf(rests, '')).toBeNull();
  });
});

describe('a dataset saved again', () => {
  it('keeps the options saved that its draft does not hold', () => {
    const saved = { type: 'pixel_spectra', data: 'a.fits', mask: 'm.fits', beam: { bmaj: 3 }, rpix: [1, 2], spectral: { rest: '1 GHz', frame: 'lsrk', rpix: 4 } };
    const options = { type: 'pixel_spectra', data: 'b.fits', spectral: { convention: 'radio' } };
    expect(savedAgain('cube', saved, options, false)).toEqual({ ...options, beam: { bmaj: 3 }, rpix: [1, 2], spectral: { convention: 'radio', frame: 'lsrk', rpix: 4 } });
    // (of files that prep made, not the reference pixels, which a crop moves)
    expect(savedAgain('cube', saved, options, true)).toEqual({ ...options, beam: { bmaj: 3 }, spectral: { convention: 'radio', frame: 'lsrk' } });
  });

  it('keeps the options of each moment map saved', () => {
    const saved = { type: 'pixel_moments', moment0: { data: 'a.fits', beam: { bmaj: 3 } }, moment1: { data: 'v.fits' }, rota: 10 };
    const options = { type: 'pixel_moments', moment0: { data: 'b.fits' } };
    expect(savedAgain('moments', saved, options, false)).toEqual({ type: 'pixel_moments', moment0: { data: 'b.fits', beam: { bmaj: 3 } }, rota: 10 });
  });
});
