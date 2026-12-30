import { describe, expect, it } from 'vitest';
import type { Channels, SkyField } from '@/shared/api/contract';
import { KMS } from '@/shared/lib/units';
import { dataErrorsText, gridText } from './words';

describe('the grid of an observation', () => {
  const field: SkyField = {
    nx: 44,
    ny: 40,
    pixel_scale: [8, 8],
    centre: [0, 0],
    width: 352,
    height: 320,
    rotation: 0,
  };
  const channels: Channels = {
    quantity: 'velocity',
    unit: KMS,
    convention: null,
    medium: null,
    frame: null,
    rest: null,
    first: 200,
    last: 656,
    width: -12,
    nchannels: 40,
  };

  it('is its pixels and its channels', () => {
    expect(gridText({ field, channels, nregions: null })).toBe('44 × 40 px of 8″, 40 × 12 km/s');
  });

  it('is its regions, of data in regions', () => {
    expect(gridText({ field, channels: null, nregions: 1 })).toBe('1 region');
  });

  it('is nothing while it is not known', () => {
    expect(gridText({ field: null, channels: null, nregions: null })).toBe('');
  });
});

describe('the errors of data', () => {
  const none = { item: 'velocity', has_errors: false, unit: KMS, is_unit_noise: true };

  it('are said of each item, of several', () => {
    const given = { item: 'flux', has_errors: true, unit: 'Jy', is_unit_noise: false };
    expect(dataErrorsText([given])).toBe('Of its dataset');
    expect(dataErrorsText([given, none])).toBe('flux: of its dataset, velocity: none: 1 km/s each');
  });

  it('are none where the noise is fitted', () => {
    expect(dataErrorsText([{ ...none, is_unit_noise: false }])).toBe('None: its noise is fitted');
  });
});
