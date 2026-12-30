import { expect, test } from 'vitest';
import { asList, getAt, setAt } from '@/shared/lib/options';
import { ringRadii, withOpacitiesInStep } from './components';

test('an option of one item or a list reads as a list', () => {
  expect(asList(undefined)).toEqual([]);
  expect(asList({ type: 'a' })).toEqual([{ type: 'a' }]);
  expect(asList([{ type: 'a' }, { type: 'b' }])).toHaveLength(2);
  // Index 0 of a single item is the item itself
  expect(getAt({ ptraits: { type: 'a' } }, ['ptraits', 0, 'type'])).toBe('a');
  expect(getAt({ ptraits: { type: 'a' } }, ['ptraits', 1])).toBeUndefined();
});

test('setAt changes a copy, and keeps the form of a list', () => {
  const options = {
    components: [{ name: 'a', density: { ptraits: { type: 'x' } } }, { name: 'b' }],
  };
  const next = setAt(options, ['components', 0, 'density', 'ptraits', 0, 'type'], 'y');
  expect(getAt(next, ['components', 0, 'density', 'ptraits'])).toEqual({ type: 'y' });
  expect(options.components[0].density?.ptraits.type).toBe('x');
  // A single item stays single until a second one is added
  const two = setAt(next, ['components', 0, 'density', 'ptraits', 1], { type: 'z' });
  expect(getAt(two, ['components', 0, 'density', 'ptraits'])).toEqual([
    { type: 'y' },
    { type: 'z' },
  ]);
  // The other items keep their order, and a list of one item stays a list. Without items the option
  // is removed.
  const one = setAt(options, ['components', 0], undefined);
  expect(one.components).toEqual([{ name: 'b' }]);
  expect(setAt(one, ['components', 0], undefined)).toEqual({});
  expect(setAt({ a: 1, b: 2 }, ['a'], undefined)).toEqual({ b: 2 });
});

test('the rings of every form', () => {
  expect(ringRadii({ max: 4, sep: 2 })).toEqual([0, 2, 4]);
  expect(ringRadii({ max: 5, sep: 2 })).toEqual([0, 2, 4, 6]);
  expect(ringRadii({ max: 4, len: 3 })).toEqual([0, 2, 4]);
  expect(ringRadii([0, 1, 3])).toEqual([0, 1, 3]);
  expect(ringRadii({ max: 0, sep: 1 })).toEqual([]);
});

test('the coefficients of self-absorption follow the lines', () => {
  const galaxy = {
    components: [
      {
        name: 'd',
        type: 'line_thick_disk',
        lines: ['halpha', 'nii6583'],
        self_absorption: { coefficients: { type: 'uniform' } },
      },
    ],
  };
  const next = withOpacitiesInStep(galaxy);
  expect(getAt(next, ['components', 0, 'self_absorption', 'coefficients'])).toEqual({
    halpha: { type: 'uniform' },
    nii6583: { type: 'uniform' },
  });
  expect(withOpacitiesInStep(next)).toBe(next);
});
