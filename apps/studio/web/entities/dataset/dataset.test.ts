// The round trip that editing a dataset rests on: the options of prep of
// a draft, recorded by the server, give back the draft (its files and its
// edits); and the problems of a draft.
import { describe, expect, it, test } from 'vitest';
import type { DataArray } from '@/shared/api/contract';
import {
  arraysOf,
  axisRange,
  footprintOf,
  catalogueLineOf,
  catalogueRests,
  datasetOptions,
  draftOfDataset,
  draftOfPreparation,
  EMPTY_ITEM,
  errorsMadeFrom,
  fileArray,
  headerProblems,
  isReading,
  kindInfo,
  NO_EDITS,
  NO_FOOTPRINT,
  NO_SPECTRAL,
  preparedOptions,
  prepRequest,
  problemsOf,
  sameAxes,
  savedAgain,
  usedSlots,
  withPlane,
  type Draft,
  type Kind,
  type Resolved,
} from './dataset';

// (shape: the pixels along x and y, and the channels)
function array(
  index: number,
  name: string,
  shape: number[],
  axes = ['RA---TAN', 'DEC--TAN', 'VRAD'],
): DataArray {
  return {
    index,
    name,
    shape: shape.toReversed(),
    axes: axes
      .slice(0, shape.length)
      .map((ctype) => ({ ctype, cunit: '' }))
      .toReversed(),
    unit: 'Jy/beam',
    pixel_scale: null,
    sky: null,
    beam: null,
    channel_beams: [],
    rms: null,
    error_kind: null,
    mask_kind: null,
    is_velocity_ambiguous: false,
    spectral: null,
    velocities: null,
    header_range: null,
    problems: [],
    planes: [],
  };
}

// (the library's schema of datasets, in short: one of moments, of three
// maps and an option of its grid)
const DATA_FILES = {
  anyOf: [
    { type: 'object', properties: { data: {}, unit: {} }, required: ['data'] },
    { type: 'null' },
  ],
};
const DEFS = {
  dataset: {
    oneOf: [
      {
        type: 'object',
        properties: {
          type: { const: 'pixel_moments' },
          moment0: { ...DATA_FILES, title: 'Moment 0' },
          moment1: { ...DATA_FILES, title: 'Moment 1' },
          h3: { ...DATA_FILES, title: 'Gauss-Hermite h3' },
          rota: { type: 'number' },
        },
      },
    ],
  },
};
const KIND = {
  cube: kindInfo('cube', DEFS),
  image: kindInfo('image', DEFS),
  moments: kindInfo('moments', DEFS),
};

// What is known of files (stale: those described for other inputs, being read
// again), as useDataFiles looks it up
const known =
  (files: Record<string, DataArray[]>, stale: string[] = []) =>
  (file: string) => ({
    file: files[file] && { file, arrays: files[file], preparation: null },
    current: !stale.includes(file),
  });

function resolve(
  kind: Kind,
  draft: Draft,
  files: Record<string, DataArray[]>,
  stale: string[] = [],
): Resolved {
  const ndim = kind === 'cube' ? 3 : 2;
  const reading = { spectral: {} };
  return {
    kind,
    slots: usedSlots(KIND[kind], draft),
    draft,
    arrays: Object.fromEntries(
      Object.entries(draft.items).map(([key, item]) => [
        key,
        arraysOf(item, known(files, stale), ndim),
      ]),
    ),
    footprint: NO_FOOTPRINT,
    reading,
  };
}

describe('the maps of a dataset of moments', () => {
  it("are the data items of the library's type, in its order, with its titles", () => {
    expect(KIND.moments.slots).toEqual([
      { key: 'moment0', title: 'Moment 0', quantity: 'Intensity', colours: 'sequential' },
      { key: 'moment1', title: 'Moment 1', quantity: 'Velocity', colours: 'median' },
      { key: 'h3', title: 'Gauss-Hermite h3', quantity: undefined, colours: 'zero' },
    ]);
  });
});

describe('a map that nothing is given of', () => {
  const files = { 'p/v.fits': [array(0, 'PRIMARY', [40, 30])] };
  const draft = (moment1: Draft['items'][string]): Draft => ({
    items: { moment0: EMPTY_ITEM, moment1 },
    spectral: NO_SPECTRAL,
    edits: NO_EDITS,
  });
  it('is left out once another has something', () => {
    const resolved = resolve(
      'moments',
      draft({ ...EMPTY_ITEM, files: { data: { file: 'p/v.fits' } } }),
      files,
    );
    expect(problemsOf(resolved)).toEqual([]);
    expect(datasetOptions(resolved, 'p')).toEqual({
      type: 'pixel_moments',
      moment1: { data: { file: 'v.fits', hdu: 'PRIMARY' } },
    });
    expect(prepRequest(resolved).options).toMatchObject({ file_d: ['p/v.fits'] });
  });
  it('is one problem of them all while none has', () => {
    expect(problemsOf(resolve('moments', draft(EMPTY_ITEM), files))).toEqual([
      { severity: 'error', path: ['files'], message: 'no map has data' },
    ]);
  });
  it('needs its data once it has anything else', () => {
    expect(
      problemsOf(resolve('moments', draft({ ...EMPTY_ITEM, errorValue: '2' }), files)),
    ).toEqual([{ severity: 'error', path: ['moment1', 'data'], message: 'missing' }]);
  });
});

it('a mask marks what its header states, unless the user says', () => {
  // (as the flags of MaNGA do: not 0 where values are bad)
  const files = {
    'p/data/map.fits': [
      array(0, 'FLUX', [40, 30]),
      { ...array(1, 'MASK', [40, 30]), mask_kind: 'invalid' as const },
    ],
  };
  const chosen = {
    data: { file: 'p/data/map.fits', array: 'FLUX' },
    mask: { file: 'p/data/map.fits', array: 'MASK' },
  };
  const options = (maskKind: 'valid' | null) => {
    const items = { [KIND.image.first[0]]: { ...EMPTY_ITEM, files: chosen, maskKind } };
    return datasetOptions(
      resolve('image', { items, spectral: NO_SPECTRAL, edits: NO_EDITS }, files),
      'p',
    );
  };
  expect(options(null)).toMatchObject({ mask_kind: 'invalid' });
  expect(options('valid')).not.toHaveProperty('mask_kind');
});

describe('a draft prepared and edited again', () => {
  it('gives back the files and the edits of a cube', () => {
    // (of errors whose header says they are variances, as that of MUSE does)
    const files = {
      'p/data/cube.fits': [
        array(0, 'PRIMARY', [40, 30, 20]),
        { ...array(1, 'STAT', [40, 30, 20]), error_kind: 'variance' as const },
      ],
    };
    const draft: Draft = {
      items: {
        cube: {
          files: {
            data: { file: 'p/data/cube.fits' },
            error: { file: 'p/data/cube.fits', array: 'STAT' },
          },
          errorValue: null,
          errorKind: null,
          maskKind: 'valid',
          unit: '',
        },
      },
      spectral: {
        kind: null,
        convention: 'radio',
        line: '',
        unit: '',
        redshift: '',
        axisUnit: '',
        medium: 'air',
      },
      edits: {
        ...NO_EDITS,
        x: ['2', '30'],
        channels: ['5', '14'],
        values: { cube: { below: '0.001', above: '', sigma: '' } },
        regions: '1',
        minify: true,
      },
    };
    const request = prepRequest(resolve('cube', draft, files));
    expect(request.options).toMatchObject({
      roi_spat: [2, 31, 0, 30],
      roi_spec: [5, 15],
      clip_min: 0.001,
      error_kind: 'variance',
      spectral: { convention: 'radio', medium: 'air' },
    });
    const [data, error] = ['p/data/prep_cube.fits', 'p/data/prep_cube_error.fits'];
    const made = [{ data, error, mask: null, footprint: null }];
    const dataset = preparedOptions(resolve('cube', draft, files), made, 'p');
    const again = draftOfPreparation(
      KIND.cube,
      dataset,
      { ...request, files: made, time: '' },
      'p',
    );
    expect(again.items.cube.files).toEqual({
      data: { file: 'p/data/cube.fits', array: 'PRIMARY' },
      error: { file: 'p/data/cube.fits', array: 'STAT' },
    });
    expect(again.items.cube.errorKind).toBe('variance');
    expect(again.spectral).toEqual(draft.spectral);
    expect(again.edits).toEqual({ ...draft.edits, y: ['0', '29'] });
    expect(again.spectral.convention).toBe('radio');
  });

  it('finds each moment map in the lists of prep', () => {
    const map = (name: string) => [array(0, name, [10, 8])];
    const files = { 'data/m0.fits': map('M0'), 'data/m1.fits': map('M1') };
    const draft: Draft = {
      items: {
        moment0: { ...EMPTY_ITEM, files: { data: { file: 'data/m0.fits' } } },
        moment1: { ...EMPTY_ITEM, files: { data: { file: 'data/m1.fits' } } },
      },
      spectral: NO_SPECTRAL,
      edits: { ...NO_EDITS, values: { moment1: { below: '', above: '300', sigma: '' } } },
    };
    const request = prepRequest(resolve('moments', draft, files));
    expect(request.options).toMatchObject({
      file_d: ['data/m0.fits', 'data/m1.fits'],
      clip_max: [null, 300],
      clip_min: null,
    });
    const made = ['data/prep_m0.fits', 'data/prep_m1.fits'].map((data) => ({
      data,
      error: null,
      mask: null,
      footprint: null,
    }));
    const dataset = preparedOptions(resolve('moments', draft, files), made, '.');
    expect(dataset).toEqual({
      type: 'pixel_moments',
      moment0: { data: 'data/prep_m0.fits' },
      moment1: { data: 'data/prep_m1.fits' },
    });
    const again = draftOfPreparation(
      KIND.moments,
      dataset,
      { ...request, files: made, time: '' },
      '.',
    );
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
  const restMissing = {
    severity: 'error' as const,
    path: ['spectral', 'rest'],
    message: 'AWAV axis: rest missing',
  };
  const missing = { 'ifu.fits': [{ ...ifu['ifu.fits'][0], problems: [restMissing] }] };
  const other = { severity: 'error' as const, path: ['unit'], message: "BUNIT 'JY/BEAM' invalid" };
  const unit = { 'ifu.fits': [{ ...ifu['ifu.fits'][0], problems: [other] }] };

  it('has the problems the library finds of the files, under their item', () => {
    expect(problemsOf(resolve('cube', draft(''), missing))).toEqual([
      { ...restMissing, path: ['cube', 'spectral', 'rest'] },
    ]);
    expect(problemsOf(resolve('cube', draft(''), unit))).toEqual([
      { ...other, path: ['cube', 'unit'] },
    ]);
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

describe('the array of a file of several', () => {
  const muse = {
    'muse.fits': [
      array(1, 'DATA', [8, 7, 6]),
      array(2, 'STAT', [8, 7, 6]),
      array(3, 'DQ', [8, 7, 6]),
    ],
    'mask.fits': [array(0, 'PRIMARY', [8, 7, 6])],
  };
  const cube = (files: Draft['items'][string]['files']) =>
    resolve(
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
    expect(problemsOf(resolved)).toEqual([
      { severity: 'error', path: ['cube', 'error'], message: 'errors array not chosen' },
      { severity: 'error', path: ['cube', 'mask'], message: 'mask array not chosen' },
    ]);
    // (chosen, or the only one of its file)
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
    expect(problemsOf(resolved)).toEqual([
      { severity: 'error', path: ['footprint'], message: 'footprint array not chosen' },
    ]);
  });
});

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
  const draft = (chosen: Draft['items'][string]['files']): Draft => ({
    items: { moment1: { ...EMPTY_ITEM, files: chosen } },
    spectral: NO_SPECTRAL,
    edits: NO_EDITS,
  });
  const moments = (chosen: Draft['items'][string]['files']) =>
    resolve('moments', draft(chosen), maps);

  it('is asked for, of the data, their errors and their mask', () => {
    expect(problemsOf(moments(files()))).toEqual([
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
    expect(problemsOf(moments(files(2)))).toEqual([]);
    // (an array of one image has none)
    expect(moments({ data: { file: 'maps.fits' } }).arrays.moment1.found.data?.name).toBe('SNR');
    expect(problemsOf(moments({ data: { file: 'maps.fits' } }))).toEqual([]);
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
    const chosen = (now: Draft['items'][string]['files'], role: 'data' | 'error', plane: number) =>
      withPlane(draft(now).items.moment1, moments(now).arrays.moment1, role, plane).files;
    expect(chosen(files(), 'data', 2)).toEqual(files(2));
    expect(chosen(files(2), 'data', 1)).toEqual(files(1));
    const apart = { ...files(2), error: of(0)('GVEL_IVAR') };
    expect(chosen(files(2), 'error', 0)).toEqual(apart);
    expect(chosen(apart, 'data', 1)).toEqual({ ...files(1), error: of(0)('GVEL_IVAR') });
  });
});

describe('the lines of the catalogue', () => {
  // (as the server gives them in Angstrom in air: hi21 has none)
  const catalogue = [
    {
      name: 'halpha',
      rest: { value: 6564.61, unit: 'Angstrom' },
      values: { Angstrom: 6562.797294 },
      velocity: null,
    },
    {
      name: 'hi21',
      rest: { value: 1.420405751768, unit: 'GHz' },
      values: { Angstrom: null },
      velocity: null,
    },
  ];

  it('are those of the axis, typed to 8 digits', () => {
    expect(catalogueRests(catalogue, 'Angstrom')).toEqual([{ name: 'halpha', rest: '6562.7973' }]);
    expect(catalogueRests(catalogue, 'nm')).toEqual([]);
  });

  it('name a typed rest that is one of theirs', () => {
    const rests = catalogueRests(catalogue, 'Angstrom');
    expect(catalogueLineOf(rests, '6562.7973')).toBe('halpha');
    expect(catalogueLineOf(rests, '6562.8')).toBeNull();
    expect(catalogueLineOf(rests, '')).toBeNull();
  });
});

describe('a dataset saved again', () => {
  it('keeps the options saved that its draft does not hold', () => {
    const saved = {
      type: 'pixel_spectra',
      data: 'a.fits',
      mask: 'm.fits',
      beam: { bmaj: 3 },
      rpix: [1, 2],
      spectral: { rest: '1 GHz', frame: 'lsrk', rpix: 4 },
    };
    const options = { type: 'pixel_spectra', data: 'b.fits', spectral: { convention: 'radio' } };
    expect(savedAgain(KIND.cube, saved, options, false)).toEqual({
      ...options,
      beam: { bmaj: 3 },
      rpix: [1, 2],
      spectral: { convention: 'radio', frame: 'lsrk', rpix: 4 },
    });
    // (of files that prep made, not the reference pixels, which a crop moves)
    expect(savedAgain(KIND.cube, saved, options, true)).toEqual({
      ...options,
      beam: { bmaj: 3 },
      spectral: { convention: 'radio', frame: 'lsrk' },
    });
  });

  it('keeps the options of each moment map saved', () => {
    const saved = {
      type: 'pixel_moments',
      moment0: { data: 'a.fits', beam: { bmaj: 3 } },
      moment1: { data: 'v.fits' },
      rota: 10,
    };
    const options = { type: 'pixel_moments', moment0: { data: 'b.fits' } };
    expect(savedAgain(KIND.moments, saved, options, false)).toEqual({
      type: 'pixel_moments',
      moment0: { data: 'b.fits', beam: { bmaj: 3 } },
      rota: 10,
    });
  });
});

test('two arrays have the same axes if their pixels and headers say so', () => {
  const cube: DataArray = {
    ...array(0, 'PRIMARY', [40, 30, 20]),
    header_range: [4.7e-7, 9.3e-7],
  };
  expect(sameAxes(cube, { ...cube, name: 'LINE', unit: 'erg' })).toBe(true);
  expect(sameAxes(cube, { ...cube, shape: [21, 30, 40] })).toBe(false);
  expect(
    sameAxes(cube, { ...cube, axes: cube.axes.map(({ ctype }) => ({ ctype, cunit: 'm' })) }),
  ).toBe(false);
  expect(sameAxes(cube, { ...cube, header_range: [4.8e-7, 9.3e-7] })).toBe(false);
  expect(sameAxes(cube, { ...cube, header_range: null })).toBe(false);
});

describe('what the values of a spectral axis span', () => {
  it('is in km/s for the units of velocities, and in the unit for the others', () => {
    expect(axisRange([2e5, 6.56e5], 'm/s')).toBe('200 to 656 km/s');
    expect(axisRange([2e5, 6.56e5], 'km/s')).toBe('200 000 to 656 000 km/s');
    expect(axisRange([1.925, 2.4997], 'um')).toBe('1.925 to 2.5 µm');
  });
  it('is from the lowest, whatever the order of the channels', () => {
    expect(axisRange([975651.273, 280918.898], 'm/s')).toBe('280.9 to 975.7 km/s');
  });
  it('is nothing without values', () => {
    expect(axisRange(null, 'm/s')).toBeUndefined();
  });
});

describe('the errors that prep makes', () => {
  const slots = [{ key: 'cube' }] as Resolved['slots'];
  const of = (
    edits: Partial<typeof NO_EDITS>,
    item: Partial<typeof EMPTY_ITEM> = {},
    kind: Kind = 'cube',
  ) =>
    errorsMadeFrom({
      kind,
      slots,
      draft: {
        items: { cube: { ...EMPTY_ITEM, ...item } },
        spectral: NO_SPECTRAL,
        edits: { ...NO_EDITS, ...edits },
      },
    });
  it('are of the noise of each channel, or of the noise added', () => {
    expect(of({})).toBeNull();
    expect(of({ noise: true })).toBe('noise');
    expect(of({ noise: true, added: '0.1' })).toBe('added');
    expect(of({ noise: true }, {}, 'image')).toBeNull();
    expect(of({ added: '0.1' }, {}, 'image')).toBe('added');
  });
  it('are none of data with errors', () => {
    expect(of({ noise: true }, { errorValue: '0.002' })).toBeNull();
    expect(of({ noise: true }, { files: { error: { file: 'e.fits' } as never } })).toBeNull();
  });
});
