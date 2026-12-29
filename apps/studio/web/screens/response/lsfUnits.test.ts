import { describe, expect, it } from 'vitest';
import { KMS } from '@/shared/lib/units';
import { unitsOf } from './lsfUnits';

const KINDS = { wavelength: ['Angstrom', 'nm'], frequency: ['GHz'], velocity: ['km/s'] };
const width = (unit: string, kind: string) => ({ unit, kind });

describe('the units of the widths of an LSF', () => {
  it('are km/s by itself, of velocities and of a point', () => {
    expect(unitsOf([width('m/s', 'velocity')], KINDS)).toMatchObject({ own: KMS, rest: null });
    expect(unitsOf([], KINDS)).toMatchObject({ own: KMS, rest: null, areOfChannels: false });
  });

  it('need the rest of a line, of wavelengths and frequencies', () => {
    const units = unitsOf([width('nm', 'wavelength'), width('Angstrom', 'wavelength')], KINDS);
    expect(units.own).toBe('nm');
    expect(units.rest).toEqual({ kinds: { wavelength: ['Angstrom', 'nm'] }, unit: 'nm' });
  });

  it('need the channels of the data, of pixels', () => {
    expect(unitsOf([width('pix', 'pixels')], KINDS)).toEqual({
      own: 'pix',
      rest: null,
      areOfChannels: true,
      given: [],
    });
    expect(unitsOf([width('pix', 'pixels'), width('GHz', 'frequency')], KINDS)).toMatchObject({
      own: 'GHz',
      areOfChannels: true,
    });
  });

  it('share no axis if they are of several kinds', () => {
    const units = unitsOf([width('Angstrom', 'wavelength'), width('km/s', 'velocity')], KINDS);
    expect(units.own).toBeNull();
    expect(units.given).toEqual(['Angstrom', 'km/s']);
  });
});
