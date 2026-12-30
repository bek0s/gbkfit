import { expect, test } from 'vitest';
import { likeDataset, retypedObservation, withSampling } from './otherKind';

test('another kind keeps the options it takes alike', () => {
  // A cube, an image and a slit. The cube and the image have the same kind of size, a pair, and the
  // slit has a single number. The instruments of the cube and the image both have a PSF, but the
  // image has no LSF. All accept a tracer of lines, each with its own description of it.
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
  // The cube has no size, so the slit gets none either
  expect(retypedObservation({ type: 'pixel_spectra' }, cube, slit, 'slit_spectra', defs)).toEqual({
    type: 'slit_spectra',
    slit_width: 1,
  });
});

test('the sampling of a dataset replaces that of an observation, and nothing else', () => {
  // The channels and the flux floor belong to the cube that the maps are measured from, so they
  // stay. The regions are removed, because the data give them in a fit.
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
  // The number of channels is not kept, so that the cube of the maps covers all velocities of the
  // data
  expect(
    likeDataset(cube, { type: 'pixel_moments', sampling: { size: [6, 5] }, psf: null }, defs),
  ).toEqual({
    ...cube,
    type: 'pixel_moments',
    size: [6, 5],
    spectral: { step: 10, convention: 'radio' },
  });
});
