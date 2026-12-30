import { expect, test } from 'vitest';
import { asList, asOneOrList, getAt, setAt, startsWith, withKey } from './options';

test('options that are one item or a list are read as a list', () => {
  const [disk, halo] = [{ type: 'disk' }, { type: 'halo' }];
  expect([asList(disk), asList([disk, halo]), asList(null), asList('disk')]).toEqual([
    [disk],
    [disk, halo],
    [],
    [],
  ]);
  expect([asOneOrList([]), asOneOrList([disk]), asOneOrList([disk, halo])]).toEqual([
    undefined,
    disk,
    [disk, halo],
  ]);
});

test('an option set to nothing is gone', () => {
  expect(withKey({ a: 1, b: 2 }, 'a', undefined)).toEqual({ b: 2 });
  expect(withKey({ b: 2 }, 'a', null)).toEqual({ a: null, b: 2 });
});

test('the one item of an option is read as the first of a list', () => {
  const options = { traits: { type: 'flat', at: [1, 2] } };
  expect(getAt(options, ['traits', 0, 'type'])).toBe('flat');
  expect(getAt(options, ['traits', 'at', 1])).toBe(2);
  expect(getAt(options, ['traits', 1, 'type'])).toBeUndefined();
  expect(getAt(options, ['traits', 'type', 'no'])).toBeUndefined();
});

test('one item stays one until a second comes, and is one again as that goes', () => {
  const one = { traits: { type: 'flat' } };
  expect(setAt(one, ['traits', 0, 'type'], 'arctan')).toEqual({ traits: { type: 'arctan' } });
  const two = setAt(one, ['traits', 1], { type: 'tanh' });
  expect(two).toEqual({ traits: [{ type: 'flat' }, { type: 'tanh' }] });
  expect(setAt(two, ['traits', 0], undefined)).toEqual({ traits: [{ type: 'tanh' }] });
  expect(setAt(one, ['traits', 0], undefined)).toEqual({});
});

test('a value is set on a copy, with what leads to it', () => {
  const options = { spectral: { size: 10 } };
  expect(setAt(options, ['spectral', 'step'], 5)).toEqual({ spectral: { size: 10, step: 5 } });
  expect(setAt(options, ['instrument', 'psf', 'fwhm'], 3)).toEqual({
    spectral: { size: 10 },
    instrument: { psf: { fwhm: 3 } },
  });
  expect(options).toEqual({ spectral: { size: 10 } });
});

test('a path starts with itself and with those above it', () => {
  expect(startsWith(['mass', 1, 'type'], ['mass', 1])).toBe(true);
  expect(startsWith(['mass', 1], ['mass', 1])).toBe(true);
  expect(startsWith(['mass'], ['mass', 1])).toBe(false);
  expect(startsWith(['mass', 2], ['mass', 1])).toBe(false);
});
