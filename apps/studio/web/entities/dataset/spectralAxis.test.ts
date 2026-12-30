import { describe, expect, it } from 'vitest';
import { axisRange, catalogueLineOf, catalogueRests } from './spectralAxis';

describe('the lines of the catalogue', () => {
  // The server gives the values in Angstrom in air. hi21 has none, because its rest is a frequency.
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
