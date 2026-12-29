import { expect, test } from 'vitest';
import { placesOf } from './places';

test('the parts of a fit are called by their names in it, else by those of their pieces', () => {
  const setup = {
    galaxies: 'disk',
    observations: [{ name: 'cube', use: 'hi' }, 'image', { type: 'pixel_spectra' }],
    datasets: ['data', null, { type: 'pixel_spectra' }],
  };
  expect(placesOf(setup)).toEqual([
    { path: ['galaxies', 0], label: 'The galaxy disk' },
    { path: ['observations', 0], label: 'The observation cube' },
    { path: ['observations', 1], label: 'The observation image' },
    { path: ['observations', 2], label: 'The observation written in the fit' },
    { path: ['datasets', 0], label: 'The dataset data' },
    { path: ['datasets', 2], label: 'The dataset written in the fit' },
  ]);
});
