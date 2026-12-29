import { expect, test } from 'vitest';
import { address, nameNow, parseAddress, sameScreen, type Screen } from './navigation';
import { latestFirst } from '../components/remember';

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

test('the name something has now is followed through its renames', () => {
  const exists = (name: string) => ['c', 'd'].includes(name);
  expect(nameNow('a', { a: 'b', b: 'c' }, exists)).toBe('c');
  // (a new one of an old name is itself)
  expect(nameNow('d', { d: 'c' }, exists)).toBe('d');
  expect(nameNow('a', { a: 'b', b: 'a' }, exists)).toBe(null);
  expect(nameNow('a', {}, exists)).toBe(null);
});

test('the latest item comes first, once, in a list cut to its length', () => {
  expect(latestFirst(['a', 'b', 'c'], 'c', 2)).toEqual(['c', 'a']);
});
