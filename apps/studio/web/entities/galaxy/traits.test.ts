import { expect, test } from 'vitest';
import type { Path } from '@/shared/lib/options';
import {
  isHeightShared,
  withHeight,
  withHeightShared,
  withoutTrait,
  withTrait,
  type TraitPlace,
} from './traits';

const PLACE: TraitPlace = {
  traits: ['components', 0, 'vptraits'],
  heights: ['components', 0, 'vhtraits'],
};
const [ARCTAN, TANH, UNIFORM] = ['arctan', 'tanh', 'uniform'].map((type) => ({ type }));
const [HIGH, LOW] = [{ type: 'exponential' }, { type: 'gauss' }];

const disk = (vptraits: unknown, vhtraits?: unknown) => ({
  components: { ...(vhtraits === undefined ? {} : { vhtraits }), vptraits },
});

test('a trait is added with a height of its own, unless they share one', () => {
  expect(withTrait(disk(ARCTAN, HIGH), PLACE, TANH, LOW)).toEqual(
    disk([ARCTAN, TANH], [HIGH, LOW]),
  );
  expect(withTrait(disk([ARCTAN, TANH], HIGH), PLACE, UNIFORM, LOW)).toEqual(
    disk([ARCTAN, TANH, UNIFORM], HIGH),
  );
  expect(withTrait(disk(undefined), PLACE, TANH, null)).toEqual(disk(TANH));
});

test('a trait goes with its height, and what the others own moves', () => {
  const { options, moved } = withoutTrait(
    disk([ARCTAN, TANH, UNIFORM], [HIGH, LOW, null]),
    PLACE,
    1,
  );
  expect(options).toEqual(disk([ARCTAN, UNIFORM], [HIGH, null]));
  const own = (list: string, index: number): Path => ['components', 0, list, index];
  expect(moved!(own('vptraits', 0))).toEqual(own('vptraits', 0));
  expect(moved!(own('vptraits', 1))).toBe(null);
  expect(moved!(own('vptraits', 2))).toEqual(own('vptraits', 1));
  expect(moved!(own('vhtraits', 1))).toBe(null);
  expect(moved!(own('vhtraits', 2))).toEqual(own('vhtraits', 1));
  expect(moved!(['components', 0])).toEqual(['components', 0]);
});

test('a height that several traits share stays as one of them goes', () => {
  const { options, moved } = withoutTrait(disk([ARCTAN, TANH], HIGH), PLACE, 0);
  expect(options).toEqual(disk([TANH], HIGH));
  expect(moved!(['components', 0, 'vhtraits', 0])).toEqual(['components', 0, 'vhtraits', 0]);
});

test('the last trait goes with the option, and its height with it', () => {
  expect(withoutTrait(disk(ARCTAN, HIGH), PLACE, 0).options).toEqual({ components: {} });
});

test('one height for all is the first, and one for each a copy of it', () => {
  const each = disk([ARCTAN, TANH], [HIGH, LOW]);
  const one = withHeightShared(each, PLACE, true, null);
  expect(one).toEqual(disk([ARCTAN, TANH], HIGH));
  expect([isHeightShared(each, PLACE), isHeightShared(one, PLACE)]).toEqual([false, true]);
  expect(withHeightShared(one, PLACE, false, null)).toEqual(disk([ARCTAN, TANH], [HIGH, HIGH]));
  // No trait has a height yet, so the given one is used
  expect(withHeightShared(disk([ARCTAN, TANH]), PLACE, true, LOW)).toEqual(
    disk([ARCTAN, TANH], LOW),
  );
});

test('a height is given to one trait, or taken from it', () => {
  const none = disk([ARCTAN, TANH]);
  const second = withHeight(none, PLACE, 1, LOW);
  expect(second).toEqual(disk([ARCTAN, TANH], [null, LOW]));
  expect(withHeight(second, PLACE, 1, null)).toEqual(none);
  // The traits share one height, so any of them can change it
  expect(withHeight(disk([ARCTAN, TANH], HIGH), PLACE, 0, LOW)).toEqual(disk([ARCTAN, TANH], LOW));
});
