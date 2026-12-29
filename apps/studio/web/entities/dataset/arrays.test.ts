import { expect, test } from 'vitest';
import type { DataArray } from '@/shared/api/contract';
import { beamAt, kept, keptAxes, restIn, sameAxes } from './arrays';
import { array } from './testDraft';

const CUBE: DataArray = {
  index: 0,
  name: 'PRIMARY',
  shape: [20, 1, 30, 40],
  axes: ['VRAD', 'STOKES', 'DEC--SIN', 'RA---SIN'].map((ctype) => ({ ctype, cunit: '' })),
  unit: 'Jy beam-1',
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
  planes: [],
  problems: [],
};

test('a cube is of x, y and channels, without its axes of one pixel', () => {
  expect(kept(CUBE)).toEqual([40, 30, 20]);
  expect(keptAxes(CUBE).map(({ ctype }) => ctype)).toEqual(['RA---SIN', 'DEC--SIN', 'VRAD']);
});

test('the beam on a map is that of the data, or that of its channel', () => {
  const beam = { bmaj: 5, bmin: 4, bpa: 10 };
  const drawn = { major: 5, minor: 4, angle: 10 };
  expect(beamAt({ ...CUBE, beam }, null)).toEqual(drawn);
  const ofChannels = { ...CUBE, channel_beams: [{ bmaj: 6, bmin: 5, bpa: 0 }, beam] };
  expect(beamAt(ofChannels, 1)).toEqual(drawn);
  expect(beamAt(ofChannels, null)).toBeNull();
  expect(beamAt(CUBE, 1)).toBeNull();
});

test('a rest is written as an option gives it, to seven digits', () => {
  const velocities = {
    quantity: 'velocity',
    unit: 'm/s',
    convention: 'radio',
    medium: null,
    frame: 'barycentric',
    rest: { value: 1.420405751768, unit: 'GHz' },
  } as const;
  expect(restIn({ ...CUBE, spectral: velocities })).toBe('1.420406 GHz');
  expect(restIn({ ...CUBE, spectral: { ...velocities, rest: null } })).toBeNull();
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
