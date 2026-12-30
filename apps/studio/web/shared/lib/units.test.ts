import { expect, test } from 'vitest';
import { unitText } from './units';

// One unit in the spellings of the library, of astropy and of the headers of files
test.each([
  ['Jy beam-1', 'Jy/beam'],
  ['Jy / beam', 'Jy/beam'],
  ['Jy/beam', 'Jy/beam'],
  ['Jy km beam-1 s-1', 'Jy/beam km/s'],
  ['Jy km / (beam s)', 'Jy/beam km/s'],
  ['Jy km s-1', 'Jy km/s'],
  ['Jy km / s', 'Jy km/s'],
  ['km / s', 'km/s'],
  ['km s-1', 'km/s'],
  ['km / (Mpc s)', 'km/s/Mpc'],
  ['km / (kpc s)', 'km/s/kpc'],
  ['km2 / s2', 'km²/s²'],
])('%s is %s', (given, text) => expect(unitText(given)).toBe(text));

test.each([
  ['1e-10 m / s2', '×10⁻¹⁰ m/s²'],
  ['1e-17 erg / (Angstrom s cm2)', '×10⁻¹⁷ erg/Å/s/cm²'],
  ['1e+06 solMass', '×10⁶ M☉'],
  ['solMass / kpc2', 'M☉/kpc²'],
  ['solMass / solLum', 'M☉/L☉'],
  ['dex(solMass)', 'dex M☉'],
  ['dex(1)', 'dex'],
  ['1 / arcsec', '1/″'],
  ['arcsec', '″'],
  ['deg', '°'],
  ['um', 'µm'],
])('%s is by symbols, %s', (given, text) => expect(unitText(given)).toBe(text));

test('a text that is no unit stays as it is, and none is none', () => {
  expect(unitText('(km/s)^{-2}')).toBe('(km/s)^{-2}');
  expect(unitText('')).toBe('');
  expect(unitText(null)).toBe('');
});
