import { expect, test } from 'vitest';
import { kindLine } from './kinds';

test('a kind is said in the first clause of its description', () => {
  expect(kindLine('Spectra on a grid of pixels: a spectral cube of the model. More.')).toBe(
    'Spectra on a grid of pixels',
  );
  expect(kindLine('Interferometric visibilities. Their transform.')).toBe(
    'Interferometric visibilities',
  );
  expect(kindLine(undefined)).toBe('');
});
