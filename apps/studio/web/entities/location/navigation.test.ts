import { expect, test } from 'vitest';
import { address, parseAddress, sameScreen, type Screen } from './navigation';

const SCREENS: Screen[] = [
  { kind: 'home' },
  { kind: 'section', key: 'fit' },
  { kind: 'section', key: 'observations', folder: 'psfs' },
  { kind: 'block', folder: 'observations', name: 'ngc1313/hi #2' },
  { kind: 'block', folder: 'setups', name: 'hi/flat', run: 3 },
  { kind: 'new-dataset' },
];

test('every screen of a project has an address that leads back to both', () => {
  for (const project of ['.', 'surveys/ngc 1313', null]) {
    for (const screen of SCREENS)
      expect(parseAddress(address(project, screen))).toEqual({ project, screen });
  }
});

test('an address without a project is of its screen alone', () => {
  expect(parseAddress('#block/galaxies/ngc1313%2Fdisk')).toEqual({
    project: null,
    screen: { kind: 'block', folder: 'galaxies', name: 'ngc1313/disk' },
  });
});

test('an address that is not of a screen is of the home', () => {
  for (const hash of [
    '',
    '#',
    '#runs',
    '#block/galaxies',
    '#block/setups/disk/run/last',
    '#block/params/disk',
    '#block/toString/disk',
    '#section/fit/psfs',
    '#draft/observation-form',
  ]) {
    expect(parseAddress(hash)).toEqual({ project: null, screen: { kind: 'home' } });
  }
  expect(parseAddress('#project/study')).toEqual({ project: 'study', screen: { kind: 'home' } });
});

test('the screen of a fit is the same whatever the run it shows', () => {
  const fit: Screen = { kind: 'block', folder: 'setups', name: 'disk' };
  expect(sameScreen(fit, { ...fit, run: 2 })).toBe(true);
  expect(sameScreen(fit, { ...fit, name: 'other' })).toBe(false);
});
