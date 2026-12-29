import { expect, test } from 'vitest';
import { kindLine, likeDataset, retypedObservation, withPath, withSampling } from './model';
import { pairText } from '../../components/OptionRows';
import { seesLines, testGalaxy } from './testGalaxy';

test('a kind is said in the first clause of its description', () => {
  expect(kindLine('Spectra on a grid of pixels: a spectral cube of the model. More.')).toBe(
    'Spectra on a grid of pixels',
  );
  expect(kindLine('Interferometric visibilities. Their transform.')).toBe(
    'Interferometric visibilities',
  );
  expect(kindLine(undefined)).toBe('');
});

test('the test galaxy has the light that the observation sees', () => {
  expect(seesLines({ type: 'pixel_spectra' })).toBe(true);
  expect(seesLines({ type: 'pixel_moments', tracer: { type: 'losvd' } })).toBe(false);
  expect(seesLines({ type: 'pixel_brightness' })).toBe(false);
  expect(seesLines({ type: 'pixel_brightness', tracer: { type: 'lines' } })).toBe(true);
});

test('the test galaxy is placed where it is asked to be', () => {
  const { options, properties } = testGalaxy(
    { inclination: 60, angle: 40, size: 50, rotation: 150 },
    [1083, -741],
    428,
    true,
  );
  expect(properties).toMatchObject({
    disk_xpos: 1083,
    disk_ypos: -741,
    disk_vsys: 428,
    disk_incl: 60,
    disk_posa: 40,
    disk_rpt_s: 50,
    disk_vpt_vt: 150,
  });
  const [disk] = options.components as Record<string, unknown>[];
  expect(disk.type).toBe('line_thin_disk');
  expect(
    testGalaxy({ inclination: 0, angle: 0, size: 1, rotation: 0 }, [0, 0], 0, false).options
      .components,
  ).toMatchObject([{ type: 'continuum_thin_disk' }]);
});

test('another kind keeps the options it takes alike', () => {
  // (the pixels of a cube and an image alike, a slit's one; the PSF of
  // both instruments, not the LSF an image lacks; a tracer of lines, which
  // both take, in their words of each)
  const pairs = { anyOf: [{ type: 'integer' }, { type: 'array', minItems: 2, maxItems: 2 }] };
  const part = { anyOf: [{ type: 'string' }, { type: 'null' }] };
  const tracer = (types: string[]) => ({
    anyOf: [...types.map((t) => ({ $ref: `#/$defs/tracer.${t}` })), { type: 'null' }],
    title: 'Tracer',
  });
  const defs = {
    Instrument: { type: 'object', properties: { primary_beam: part, psf: part, lsf: part } },
    ImageInstrument: {
      type: 'object',
      properties: { primary_beam: part, psf: { ...part, title: 'PSF' } },
    },
    'tracer.lines': { properties: { type: { const: 'lines' } } },
    'tracer.losvd': { properties: { type: { const: 'losvd' } } },
    'tracer.continuum': { properties: { type: { const: 'continuum' } } },
  };
  const cube = {
    properties: {
      type: {},
      size: { ...pairs, description: 'of a cube' },
      spectral: {},
      instrument: { anyOf: [{ $ref: '#/$defs/Instrument' }, { type: 'null' }] },
      tracer: tracer(['lines', 'losvd']),
    },
  };
  const image = {
    properties: {
      type: {},
      size: { ...pairs, description: 'of an image' },
      instrument: { anyOf: [{ $ref: '#/$defs/ImageInstrument' }, { type: 'null' }] },
      tracer: tracer(['continuum', 'lines']),
    },
  };
  const slit = {
    properties: {
      type: {},
      size: { anyOf: [{ type: 'integer' }, { type: 'array', minItems: 1, maxItems: 1 }] },
      slit_width: {},
    },
    examples: [{ type: 'slit_spectra', size: 48, slit_width: 1 }],
  };
  const options = {
    type: 'pixel_spectra',
    size: [8, 8],
    spectral: { size: 4 },
    instrument: { psf: 'beam', lsf: 'spectrograph' },
    tracer: { type: 'lines' },
  };
  expect(retypedObservation(options, cube, image, 'pixel_brightness', defs)).toEqual({
    size: [8, 8],
    instrument: { psf: 'beam' },
    tracer: { type: 'lines' },
    type: 'pixel_brightness',
  });
  expect(
    retypedObservation(
      { ...options, tracer: { type: 'losvd' } },
      cube,
      image,
      'pixel_brightness',
      defs,
    ).tracer,
  ).toBeUndefined();
  expect(retypedObservation(options, cube, slit, 'slit_spectra', defs)).toEqual({
    type: 'slit_spectra',
    size: 48,
    slit_width: 1,
  });
  // (one without pixels, of its own, stays so)
  expect(retypedObservation({ type: 'pixel_spectra' }, cube, slit, 'slit_spectra', defs)).toEqual({
    type: 'slit_spectra',
    slit_width: 1,
  });
});

test('options are set at a path, and emptied ones removed', () => {
  expect(withPath({}, ['offsets', 'position'], true)).toEqual({ offsets: { position: true } });
  expect(withPath({ offsets: { position: true } }, ['offsets', 'position'], undefined)).toEqual({});
});

test('a pair is one number if both are the same', () => {
  expect(pairText([6, 6])).toBe('6');
  expect(pairText([114, 100])).toBe('114 × 100');
  expect(pairText([2, 2, 1])).toBe('2 × 2 × 1');
  expect(pairText(undefined)).toBe('');
});

test('the sampling of a dataset replaces that of an observation, and nothing else', () => {
  // (the channels and the flux floor of the cube of maps are its own; the
  // regions of the data come with them in a fit)
  const maps = {
    type: 'pixel_moments',
    size: [48, 48],
    rota: 3,
    regions: { ids: [1] },
    spectral: { step: 5, convention: 'optical' },
    flux_floor: 1e-3,
  };
  expect(withSampling(maps, { size: [6, 5], rota: 0, regions: null })).toEqual({
    type: 'pixel_moments',
    size: [6, 5],
    rota: 0,
    spectral: { step: 5, convention: 'optical' },
    flux_floor: 1e-3,
  });
});

test('an observation like a dataset has its kind, its sampling and its beam', () => {
  const part = { anyOf: [{ type: 'string' }, { type: 'object' }, { type: 'null' }] };
  const member = (type: string, start: object) => ({
    properties: {
      type: { const: type },
      size: {},
      spectral: { type: 'object' },
      noise: part,
      instrument: { $ref: '#/$defs/Instrument' },
    },
    examples: [{ type, ...start }],
  });
  const spectral = { size: 40, step: 10, convention: 'radio' };
  const defs = {
    Instrument: { type: 'object', properties: { psf: part, lsf: part } },
    observation: {
      oneOf: [
        member('pixel_spectra', { size: [48, 48], spectral }),
        member('pixel_moments', { size: [48, 48], spectral }),
      ],
    },
  };
  const psf = { type: 'gauss', bmaj: 3, bmin: 2, bpa: 20 };
  const channels = { size: 7, step: 4, convention: 'optical' };
  const cube = {
    type: 'pixel_spectra',
    size: [48, 48],
    spectral: { size: 4, step: 1, rval: 200 },
    noise: 'noise',
    instrument: { psf: 'beam', lsf: 'spectrograph' },
  };
  expect(
    likeDataset(
      cube,
      { type: 'pixel_spectra', sampling: { size: [6, 5], spectral: channels }, psf },
      defs,
    ),
  ).toEqual({
    ...cube,
    size: [6, 5],
    spectral: channels,
    instrument: { psf, lsf: 'spectrograph' },
  });
  // (the cube of maps: as wide as the velocities of the data, and none of
  // the channels it had)
  expect(
    likeDataset(cube, { type: 'pixel_moments', sampling: { size: [6, 5] }, psf: null }, defs),
  ).toEqual({
    ...cube,
    type: 'pixel_moments',
    size: [6, 5],
    spectral: { step: 10, convention: 'radio' },
  });
});
