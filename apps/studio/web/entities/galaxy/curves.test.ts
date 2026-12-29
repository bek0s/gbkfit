import { describe, expect, it } from 'vitest';
import type { Curve } from '@/shared/api/contract';
import { drawnAs, massCurves, motionsOf } from './curves';

const curve = (family: string, component: string | null = null, extra: Partial<Curve> = {}) => ({
  family,
  component,
  direction: null,
  unit: 'km s-1',
  values: [1, 2],
  p16: null,
  p84: null,
  ...extra,
});

describe('the curves of a galaxy', () => {
  it('are named by what they are of, with their bands', () => {
    expect(drawnAs(curve('vcirc'))).toEqual({ name: 'vcirc', values: [1, 2], band: undefined });
    expect(drawnAs(curve('speed', 'gas', { direction: 'rad', p16: [0, 1], p84: [2, 3] }))).toEqual({
      name: 'speed_gas:rad',
      values: [1, 2],
      band: { low: [0, 1], high: [2, 3] },
    });
  });

  it('are of the mass: each component of several, the total, and what rotates', () => {
    const none = new Map<string, string>();
    const names = (curves: Curve[]) => massCurves(curves, none, none).map(({ name }) => name);
    expect(names([curve('vcirc', 'dark'), curve('vcirc'), curve('rotation', 'gas')])).toEqual([
      'vcirc',
      'rotation_gas',
    ]);
    expect(
      names([
        curve('vcirc', 'dark'),
        curve('vcirc', 'stars'),
        curve('vcirc'),
        curve('vnewton', null, { values: [1, 1.5] }),
        curve('rotation', 'wind', { values: [0, null] }),
      ]),
    ).toEqual(['vcirc_dark', 'vcirc_stars', 'vnewton', 'vcirc']);
  });

  it('are of motions, in words', () => {
    const words = (curves: Curve[], quantity: 'speed' | 'dispersion') =>
      motionsOf(curves, quantity).map(({ word }) => word);
    expect(words([curve('speed'), curve('speed', null, { direction: 'ver' })], 'speed')).toEqual([
      'tangential',
      'vertical',
    ]);
    expect(words([curve('dispersion')], 'dispersion')).toEqual(['isotropic']);
  });
});
