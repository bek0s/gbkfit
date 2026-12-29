import { describe, expect, it } from 'vitest';
import { errorsText, gridText } from './words';

describe('the grid of an observation', () => {
  const pair = (x: number, y: number): [number, number] => [x, y];
  const field = {
    pixels: pair(44, 40),
    step: pair(8, 8),
    centre: pair(0, 0),
    size: pair(352, 320),
    rota: 0,
  };
  const channels = { size: 40, step: -12, first: 200, last: 656 };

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
  const none = { item: 'velocity', given: false, unit: 'km/s', unit_noise: true };

  it('are said of each item, of several', () => {
    const given = { item: 'flux', given: true, unit: 'Jy', unit_noise: false };
    expect(errorsText([given])).toBe('Of its dataset');
    expect(errorsText([given, none])).toBe('flux: of its dataset, velocity: none: 1 km/s each');
  });

  it('are none where the noise is fitted', () => {
    expect(errorsText([{ ...none, unit_noise: false }])).toBe('None: its noise is fitted');
  });
});
