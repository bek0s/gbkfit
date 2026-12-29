import { expect, test } from 'vitest';
import type { DataArray } from '@/shared/api/contract';
import { beamAt, kept, keptAxes, restIn } from './arrays';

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
